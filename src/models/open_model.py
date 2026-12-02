"""Open-source model wrapper with hidden state extraction via HuggingFace transformers."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from PIL import Image

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from src.models.base import BaseModel, PredictionResult
from src.utils.hidden_states import (
    LayerwiseStates,
    extract_hidden_states_from_output,
    subsample_hidden_state_tokens,
)

logger = logging.getLogger("instability")


def _parse_torch_version(version: str | None) -> tuple[int, int, int] | None:
    """Parse a torch version like `2.5.1+cu121` into a comparable tuple."""
    if not version:
        return None
    match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)", version)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _ensure_transformers_compatibility_shims() -> None:
    """Patch known loader API mismatches across transformers versions."""
    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        return

    # Newer transformers releases may access `model.all_tied_weights_keys`
    # during `from_pretrained(..., recompute_mapping=False)`, while some
    # remote-code model classes only expose the older tied-weight helpers.
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        def _get_all_tied_weights_keys(self: Any) -> dict[str, str]:
            cached = getattr(self, "_s3e_all_tied_weights_keys", None)
            if cached is not None:
                return cached
            return self.get_expanded_tied_weights_keys(all_submodels=True)

        def _set_all_tied_weights_keys(self: Any, value: dict[str, str]) -> None:
            object.__setattr__(self, "_s3e_all_tied_weights_keys", value)

        PreTrainedModel.all_tied_weights_keys = property(  # type: ignore[attr-defined]
            _get_all_tied_weights_keys,
            _set_all_tied_weights_keys,
        )


class OpenModel(BaseModel):
    """Wrapper for open-source multimodal models loaded via HuggingFace.

    Supports models from families: Qwen3-VL, Gemma-3, InternVL3, Molmo2, Llama-3.2-Vision, Phi-3.5-Vision, GLM-V.
    Provides full white-box access including hidden state extraction.
    """

    def __init__(
        self,
        name: str,
        family: str,
        size: str,
        hf_model_id: str,
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 128,
        prediction_mode: str = "generate",
    ):
        super().__init__(
            name=name,
            family=family,
            size=size,
            track="whitebox",
            prediction_mode=prediction_mode,
        )
        self.hf_model_id = hf_model_id
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._internvl_use_chat_api = False

    def _configure_padding_side(self) -> None:
        """Use left padding for decoder-only batched generation."""
        tokenizer = self._tokenizer
        if tokenizer is not None:
            try:
                tokenizer.padding_side = "left"
            except Exception:
                pass
            try:
                if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                    tokenizer.pad_token = tokenizer.eos_token
            except Exception:
                pass

        processor_tokenizer = getattr(self._processor, "tokenizer", None)
        if processor_tokenizer is not None:
            try:
                processor_tokenizer.padding_side = "left"
            except Exception:
                pass
            try:
                if getattr(processor_tokenizer, "pad_token", None) is None and getattr(processor_tokenizer, "eos_token", None) is not None:
                    processor_tokenizer.pad_token = processor_tokenizer.eos_token
            except Exception:
                pass

    def _generation_kwargs(self, max_new_tokens: int | None = None) -> dict[str, Any]:
        """Build deterministic generation kwargs without noisy HF pad-token warnings."""
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens if max_new_tokens is None else int(max_new_tokens),
            "do_sample": False,
        }
        pad_token_id = self._resolve_generation_token_id("pad_token_id")
        if pad_token_id is None:
            pad_token_id = self._resolve_generation_token_id("eos_token_id")
        if pad_token_id is not None:
            kwargs["pad_token_id"] = pad_token_id
        if self.family == "phi3v":
            # Phi-3.5-Vision remote code can still reference the removed
            # DynamicCache.seen_tokens attribute in newer transformers.
            kwargs["use_cache"] = False
        return kwargs

    def _resolve_generation_token_id(self, attr: str) -> int | list[int] | None:
        """Resolve a tokenizer/model generation token id if the backend exposes one."""
        candidates = [
            self._tokenizer,
            getattr(self._processor, "tokenizer", None),
            getattr(self._model, "generation_config", None),
            getattr(self._model, "config", None),
        ]
        for candidate in candidates:
            token_id = getattr(candidate, attr, None)
            if token_id is not None:
                return token_id
        return None

    def _log_runtime_device_info(self) -> None:
        """Log whether this run can use GPU or will fall back to CPU."""
        if torch is None:
            logger.warning(
                "Runtime device: CPU | visible_gpus=0 | reason=torch not installed"
            )
            return

        visible_gpus = 0
        cuda_available = False
        cuda_error: str | None = None

        try:
            visible_gpus = int(torch.cuda.device_count())
        except Exception as exc:
            cuda_error = str(exc)

        try:
            cuda_available = bool(torch.cuda.is_available())
        except Exception as exc:
            cuda_error = str(exc)

        if cuda_available:
            logger.info(
                "Runtime device: GPU | visible_gpus=%d | requested_device=%s | dtype=%s",
                visible_gpus,
                self.device,
                self.dtype,
            )
        elif visible_gpus > 0:
            detail = f" | reason={cuda_error}" if cuda_error else ""
            logger.warning(
                "Runtime device: CPU | visible_gpus=%d | requested_device=%s | dtype=%s%s",
                visible_gpus,
                self.device,
                self.dtype,
                detail,
            )
        else:
            logger.info(
                "Runtime device: CPU | visible_gpus=0 | requested_device=%s | dtype=%s",
                self.device,
                self.dtype,
            )

    def _ensure_glm4v_config_compat(self, max_length: int = 4096) -> None:
        """Propagate compatibility aliases across ChatGLM-style nested configs.

        GLM-V remote-code generation may consult nested config objects such as
        ``model.config`` or ``model.transformer.config``. We set the field on
        all likely holders so generation doesn't fail on missing config aliases.
        """
        if self.family != "glm4v" or self._model is None:
            return

        visited: set[int] = set()
        queue: list[Any] = [self._model, getattr(self._model, "config", None), getattr(self._model, "generation_config", None)]
        while queue:
            obj = queue.pop(0)
            if obj is None or id(obj) in visited:
                continue
            visited.add(id(obj))

            if hasattr(obj, "__dict__") or hasattr(obj, "max_length"):
                try:
                    setattr(obj, "max_length", getattr(obj, "max_length", max_length) or max_length)
                except Exception:
                    pass
                try:
                    if not hasattr(obj, "num_hidden_layers") and hasattr(obj, "num_layers"):
                        setattr(obj, "num_hidden_layers", getattr(obj, "num_layers"))
                except Exception:
                    pass

            nested_config = getattr(obj, "config", None)
            if nested_config is not None and id(nested_config) not in visited:
                queue.append(nested_config)

            for attr_name in ("transformer", "model", "language_model"):
                nested = getattr(obj, attr_name, None)
                if nested is not None and id(nested) not in visited:
                    queue.append(nested)

    def _require_runtime_compatibility(self) -> None:
        """Fail early for known model/runtime incompatibilities."""
        if self.family != "gemma3":
            return

        installed = getattr(torch, "__version__", None) if torch is not None else None
        parsed = _parse_torch_version(installed)
        minimum = (2, 6, 0)
        if parsed is None or parsed < minimum:
            found = installed or "not installed"
            raise RuntimeError(
                "Gemma-3 generation in S3E requires torch>=2.6.0, "
                f"but found torch={found}. "
                "Recreate the environment with a newer torch build before running Gemma-3."
            )

    def load(self) -> None:
        """Load model and processor from HuggingFace."""
        if self._model is not None:
            return

        from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        logger.info(f"Loading model: {self.hf_model_id}")
        self._log_runtime_device_info()
        self._require_runtime_compatibility()
        _ensure_transformers_compatibility_shims()

        dtype_map = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.dtype, "auto")

        if self.family == "minicpm":
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.hf_model_id,
                trust_remote_code=True,
            )
            self._configure_padding_side()
            self._model = AutoModel.from_pretrained(
                self.hf_model_id,
                torch_dtype=torch_dtype,
                device_map=self.device,
                trust_remote_code=True,
                init_vision=True,
                init_audio=False,
                init_tts=False,
            )
            self._model.eval()
            logger.info(f"Model loaded: {self.name}")
            return

        if self.family == "glm4v":
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.hf_model_id,
                trust_remote_code=True,
            )
            self._configure_padding_side()
            self._model = AutoModelForCausalLM.from_pretrained(
                self.hf_model_id,
                torch_dtype=torch_dtype,
                device_map=self.device,
                trust_remote_code=True,
            )
            self._ensure_glm4v_config_compat()
            self._model.eval()
            logger.info(f"Model loaded: {self.name}")
            return

        self._processor = AutoProcessor.from_pretrained(
            self.hf_model_id,
            trust_remote_code=True,
        )
        if self.family == "internvl3":
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.hf_model_id,
                trust_remote_code=True,
                use_fast=False,
            )
        elif self._tokenizer is None and hasattr(self._processor, "tokenizer"):
            self._tokenizer = self._processor.tokenizer
        self._configure_padding_side()

        # InternVL3 ships a remote-code chat model rather than a standard
        # AutoModelForImageTextToText registration.
        if self.family == "internvl3":
            if self.hf_model_id.lower().endswith("-hf"):
                try:
                    from transformers import AutoModelForImageTextToText

                    self._model = AutoModelForImageTextToText.from_pretrained(
                        self.hf_model_id,
                        torch_dtype=torch_dtype,
                        device_map=self.device,
                        trust_remote_code=True,
                    )
                except ImportError:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        self.hf_model_id,
                        torch_dtype=torch_dtype,
                        device_map=self.device,
                        trust_remote_code=True,
                    )
                self._internvl_use_chat_api = False
            else:
                self._model = AutoModel.from_pretrained(
                    self.hf_model_id,
                    torch_dtype=torch_dtype,
                    device_map=self.device,
                    trust_remote_code=True,
                )
                self._internvl_use_chat_api = hasattr(self._model, "chat")
        # Several modern VLM families are registered under image-text-to-text /
        # conditional generation rather than AutoModelForCausalLM.
        elif self.family == "phi3v":
            self._model = AutoModelForCausalLM.from_pretrained(
                self.hf_model_id,
                torch_dtype=torch_dtype,
                device_map=self.device,
                trust_remote_code=True,
                _attn_implementation="eager",
            )
        # Several modern VLM families are registered under image-text-to-text /
        # conditional generation rather than AutoModelForCausalLM.
        elif self.family in {"qwen3-vl", "llava", "mllama", "molmo2"}:
            try:
                from transformers import AutoModelForImageTextToText

                self._model = AutoModelForImageTextToText.from_pretrained(
                    self.hf_model_id,
                    torch_dtype=torch_dtype,
                    device_map=self.device,
                    trust_remote_code=True,
                )
            except ImportError:
                if self.family == "qwen3-vl":
                    from transformers import Qwen3VLForConditionalGeneration

                    self._model = Qwen3VLForConditionalGeneration.from_pretrained(
                        self.hf_model_id,
                        torch_dtype=torch_dtype,
                        device_map=self.device,
                        trust_remote_code=True,
                    )
                elif self.family == "llava":
                    from transformers import LlavaNextForConditionalGeneration

                    self._model = LlavaNextForConditionalGeneration.from_pretrained(
                        self.hf_model_id,
                        torch_dtype=torch_dtype,
                        device_map=self.device,
                        trust_remote_code=True,
                    )
                else:
                    raise
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.hf_model_id,
                torch_dtype=torch_dtype,
                device_map=self.device,
                trust_remote_code=True,
            )
        self._model.eval()
        logger.info(f"Model loaded: {self.name}")

    def unload(self) -> None:
        """Release GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
        self._internvl_use_chat_api = False
        if self._processor is not None:
            del self._processor
            self._processor = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _build_prompt(self, image: Image.Image, text_a: str, text_b: str) -> str:
        """Build a two-alternative forced choice prompt."""
        return (
            f"Look at the image carefully. Which caption better describes it?\n"
            f"A: {text_a}\n"
            f"B: {text_b}\n"
            f"Answer with just A or B."
        )

    def _build_scoring_prompt(self) -> str:
        """Fixed instruction used for caption-likelihood scoring."""
        return "Describe the image in one sentence."

    def _phi3v_chat_text(
        self,
        text: str,
        add_generation_prompt: bool = False,
        assistant_text: str | None = None,
    ) -> str:
        """Render Phi-3.5-Vision chat text using its documented placeholder format."""
        prompt = f"<|user|>\n<|image_1|>\n{text}<|end|>\n"
        if assistant_text is not None:
            return f"{prompt}<|assistant|>\n{assistant_text}<|end|>\n"
        if add_generation_prompt:
            return f"{prompt}<|assistant|>\n"
        return prompt

    def _prepare_inputs(
        self,
        image: Image.Image | list[Image.Image],
        text: str | list[str],
        add_generation_prompt: bool = False,
    ) -> dict[str, Any]:
        """Tokenize an image-text input, using chat templates when available."""
        self.load()

        if self.family == "glm4v":
            if isinstance(image, list) or isinstance(text, list):
                raise ValueError("GLM-V batched tokenization uses per-sample fallback in this wrapper")
            inputs = self._tokenizer.apply_chat_template(
                [{"role": "user", "image": image, "content": text}],
                add_generation_prompt=add_generation_prompt,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            return {
                k: v.to(self._model.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

        if self.family == "molmo2":
            if isinstance(image, list) or isinstance(text, list):
                raise ValueError("Molmo2 batched tokenization uses per-sample fallback in this wrapper")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": text},
                    ],
                }
            ]
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_dict=True,
                return_tensors="pt",
            )
            return {
                k: v.to(self._model.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

        if self.family == "phi3v":
            if isinstance(image, list) or isinstance(text, list):
                raise ValueError("Phi-3.5-Vision batched tokenization uses per-sample fallback in this wrapper")
            processor_text = self._phi3v_chat_text(
                str(text),
                add_generation_prompt=add_generation_prompt,
            )
            inputs = self._processor(
                text=processor_text,
                images=image,
                return_tensors="pt",
            )
            return {
                k: v.to(self._model.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

        processor_text = text
        if hasattr(self._processor, "apply_chat_template") and self.family in {"qwen3-vl", "gemma3", "internvl3", "llava", "mllama", "molmo2"}:
            texts = text if isinstance(text, list) else [text]
            rendered = []
            for text_item in texts:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": text_item},
                        ],
                    }
                ]
                rendered.append(
                    self._processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                    )
                )
            processor_text = rendered if isinstance(text, list) else rendered[0]

        processor_images = image
        if isinstance(text, list) and isinstance(image, list) and self.family in {"qwen3-vl", "gemma3", "internvl3", "llava", "mllama", "molmo2"}:
            # Multimodal chat-template processors expect one image-list per prompt.
            processor_images = [[img] for img in image]

        inputs = self._processor(
            text=processor_text,
            images=processor_images,
            padding=True,
            return_tensors="pt",
        )
        return {
            k: v.to(self._model.device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

    def _decode_generated_batch(
        self,
        outputs: Any,
        input_ids: Any,
        attention_mask: Any | None = None,
    ) -> list[str]:
        """Decode generated continuations for each sample in a batch."""
        sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
        if sequences is None:
            raise RuntimeError("Model.generate returned no sequences")
        responses = []
        for row_idx in range(sequences.shape[0]):
            if attention_mask is not None:
                input_len = int(attention_mask[row_idx].sum().item())
            elif input_ids is not None:
                input_len = int(input_ids[row_idx].shape[0])
            else:
                input_len = 0
            generated = sequences[row_idx][input_len:]
            decoder = self._tokenizer if self.family == "glm4v" else self._processor
            responses.append(
                decoder.decode(generated, skip_special_tokens=True).strip()
            )
        return responses

    def _parse_choice(self, response: str) -> str:
        return "agree" if "A" in response.upper()[:3] else "stress"

    def _messages_for_text(
        self,
        text: str,
        add_generation_prompt: bool = False,
        assistant_text: str | None = None,
    ) -> str:
        if self.family == "phi3v":
            return self._phi3v_chat_text(
                text,
                add_generation_prompt=add_generation_prompt,
                assistant_text=assistant_text,
            )
        if hasattr(self._processor, "apply_chat_template") and self.family in {"qwen3-vl", "gemma3", "internvl3", "llava", "mllama", "molmo2"}:
            messages: list[dict[str, Any]] = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": text},
                    ],
                }
            ]
            if assistant_text is not None:
                messages.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": assistant_text}],
                    }
                )
            return self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        if assistant_text is not None:
            return f"{text}\n{assistant_text}"
        return text

    def _score_caption(self, image: Image.Image, caption: str) -> float:
        """Score a caption by its conditional log-likelihood given the image."""
        self.load()
        if self.family == "glm4v":
            return self._score_caption_glm4v(image, caption)
        if self.family == "molmo2":
            return self._score_caption_molmo2(image, caption)
        prompt = self._build_scoring_prompt()

        prompt_text = self._messages_for_text(
            prompt,
            add_generation_prompt=True,
        )
        full_text = self._messages_for_text(
            prompt,
            add_generation_prompt=False,
            assistant_text=caption,
        )

        prompt_inputs = self._processor(
            text=prompt_text,
            images=image,
            return_tensors="pt",
        )
        full_inputs = self._processor(
            text=full_text,
            images=image,
            return_tensors="pt",
        )

        prompt_inputs = {
            k: v.to(self._model.device) if hasattr(v, "to") else v
            for k, v in prompt_inputs.items()
        }
        full_inputs = {
            k: v.to(self._model.device) if hasattr(v, "to") else v
            for k, v in full_inputs.items()
        }

        prompt_len = int(prompt_inputs["attention_mask"][0].sum().item())
        labels = full_inputs["input_ids"].clone()
        labels[:, :prompt_len] = -100
        if "attention_mask" in full_inputs:
            labels = labels.masked_fill(full_inputs["attention_mask"] == 0, -100)

        with torch.no_grad():
            outputs = self._model(
                **full_inputs,
                labels=labels,
            )

        target_tokens = int((labels != -100).sum().item())
        if target_tokens == 0:
            return float("-inf")
        return float(-outputs.loss.item())

    def _score_caption_molmo2(self, image: Image.Image, caption: str) -> float:
        """Molmo2 scoring path using its processor chat-template API."""
        prompt = self._build_scoring_prompt()

        prompt_inputs = self._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        full_inputs = self._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": caption}],
                },
            ],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )

        prompt_inputs = {
            k: v.to(self._model.device) if hasattr(v, "to") else v
            for k, v in prompt_inputs.items()
        }
        full_inputs = {
            k: v.to(self._model.device) if hasattr(v, "to") else v
            for k, v in full_inputs.items()
        }

        prompt_len = int(prompt_inputs["attention_mask"][0].sum().item())
        labels = full_inputs["input_ids"].clone()
        labels[:, :prompt_len] = -100
        if "attention_mask" in full_inputs:
            labels = labels.masked_fill(full_inputs["attention_mask"] == 0, -100)

        with torch.no_grad():
            outputs = self._model(
                **full_inputs,
                labels=labels,
            )

        target_tokens = int((labels != -100).sum().item())
        if target_tokens == 0:
            return float("-inf")
        return float(-outputs.loss.item())

    def _score_caption_glm4v(self, image: Image.Image, caption: str) -> float:
        """GLM-V scoring path using its tokenizer chat template."""
        prompt = self._build_scoring_prompt()

        prompt_inputs = self._tokenizer.apply_chat_template(
            [{"role": "user", "image": image, "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        full_inputs = self._tokenizer.apply_chat_template(
            [
                {"role": "user", "image": image, "content": prompt},
                {"role": "assistant", "content": caption},
            ],
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        prompt_inputs = {
            k: v.to(self._model.device) if hasattr(v, "to") else v
            for k, v in prompt_inputs.items()
        }
        full_inputs = {
            k: v.to(self._model.device) if hasattr(v, "to") else v
            for k, v in full_inputs.items()
        }

        prompt_len = int(prompt_inputs["attention_mask"][0].sum().item())
        labels = full_inputs["input_ids"].clone()
        labels[:, :prompt_len] = -100
        if "attention_mask" in full_inputs:
            labels = labels.masked_fill(full_inputs["attention_mask"] == 0, -100)

        with torch.no_grad():
            outputs = self._model(
                **full_inputs,
                labels=labels,
            )

        target_tokens = int((labels != -100).sum().item())
        if target_tokens == 0:
            return float("-inf")
        return float(-outputs.loss.item())

    def _predict_by_score(
        self,
        image: Image.Image,
        text_a: str,
        text_b: str,
    ) -> PredictionResult:
        score_a = self._score_caption(image, text_a)
        score_b = self._score_caption(image, text_b)
        chosen = "agree" if score_a >= score_b else "stress"
        scores = np.array([score_a, score_b], dtype=np.float64)
        scores -= scores.max()
        probs = np.exp(scores)
        probs /= probs.sum()
        confidence = float(probs[0] if chosen == "agree" else probs[1])
        return PredictionResult(
            chosen=chosen,
            confidence=confidence,
            logits={"agree": score_a, "stress": score_b},
            raw_response={"mode": "score", "agree": score_a, "stress": score_b},
        )

    def predict(
        self,
        image: Image.Image,
        text_a: str,
        text_b: str,
    ) -> PredictionResult:
        self.load()
        if self.family == "minicpm":
            return self._predict_minicpm(image, text_a, text_b)
        if self.family == "internvl3" and self._internvl_use_chat_api:
            return self._predict_internvl3(image, text_a, text_b)
        if self.prediction_mode == "score":
            return self._predict_by_score(image, text_a, text_b)

        prompt = self._build_prompt(image, text_a, text_b)
        inputs = self._prepare_inputs(
            image=image,
            text=prompt,
            add_generation_prompt=True,
        )

        with torch.no_grad():
            generation_kwargs = self._generation_kwargs()
            if self.family == "glm4v":
                self._ensure_glm4v_config_compat()
                input_len = int(inputs["attention_mask"][0].sum().item()) if "attention_mask" in inputs else int(inputs["input_ids"].shape[1])
                generation_kwargs["max_length"] = input_len + self.max_new_tokens
            outputs = self._model.generate(
                **inputs,
                **generation_kwargs,
            )

        response = self._decode_generated_batch(
            outputs,
            inputs["input_ids"],
            inputs.get("attention_mask"),
        )[0]
        chosen = self._parse_choice(response)

        return PredictionResult(
            chosen=chosen,
            confidence=None,
            raw_response=response,
        )

    def predict_batch(
        self,
        images: list[Image.Image],
        texts_a: list[str],
        texts_b: list[str],
    ) -> list[PredictionResult]:
        self.load()
        if self.family == "minicpm":
            return [
                self._predict_minicpm(image, text_a, text_b)
                for image, text_a, text_b in zip(images, texts_a, texts_b, strict=True)
            ]
        if self.family in {"glm4v", "molmo2", "phi3v"} or (
            self.family == "internvl3" and self._internvl_use_chat_api
        ):
            return [
                self.predict(image, text_a, text_b)
                for image, text_a, text_b in zip(images, texts_a, texts_b, strict=True)
            ]
        if self.prediction_mode == "score":
            return [
                self._predict_by_score(image, text_a, text_b)
                for image, text_a, text_b in zip(images, texts_a, texts_b, strict=True)
            ]

        prompts = [
            self._build_prompt(text_a=text_a, text_b=text_b, image=image)
            for image, text_a, text_b in zip(images, texts_a, texts_b, strict=True)
        ]
        inputs = self._prepare_inputs(
            image=images,
            text=prompts,
            add_generation_prompt=True,
        )

        with torch.no_grad():
            generation_kwargs = self._generation_kwargs()
            if self.family == "glm4v":
                self._ensure_glm4v_config_compat()
                batch_input_lens = inputs["attention_mask"].sum(dim=1).tolist() if "attention_mask" in inputs else [inputs["input_ids"].shape[1]] * len(images)
                generation_kwargs["max_length"] = int(max(batch_input_lens)) + self.max_new_tokens
            outputs = self._model.generate(
                **inputs,
                **generation_kwargs,
            )

        responses = self._decode_generated_batch(
            outputs,
            inputs["input_ids"],
            inputs.get("attention_mask"),
        )
        return [
            PredictionResult(
                chosen=self._parse_choice(response),
                confidence=None,
                raw_response=response,
            )
            for response in responses
        ]

    def extract_hidden_states(
        self,
        image: Image.Image,
        text: str,
        layer_indices: list[int] | None = None,
    ) -> LayerwiseStates:
        self.load()
        if self.family == "minicpm":
            raise NotImplementedError(
                "MiniCPM-o hidden-state extraction is not yet implemented in this wrapper"
            )
        inputs = self._prepare_inputs(
            image=image,
            text=text,
            add_generation_prompt=False,
        )

        with torch.no_grad():
            outputs = self._model(
                **inputs,
                output_hidden_states=True,
            )

        states_dict = extract_hidden_states_from_output(outputs, layer_indices)

        return LayerwiseStates(
            states=states_dict,
            model_name=self.name,
            metadata={"text": text},
        )

    def extract_hidden_states_batch(
        self,
        images: list[Image.Image],
        texts: list[str],
        layer_indices: list[int] | None = None,
    ) -> list[LayerwiseStates]:
        self.load()
        if self.family in {"minicpm", "glm4v", "molmo2", "phi3v"} or (
            self.family == "internvl3" and self._internvl_use_chat_api
        ):
            if self.family == "minicpm":
                raise NotImplementedError(
                    "MiniCPM-o hidden-state extraction is not yet implemented in this wrapper"
                )
            return [
                self.extract_hidden_states(image, text, layer_indices)
                for image, text in zip(images, texts, strict=True)
            ]
        inputs = self._prepare_inputs(
            image=images,
            text=texts,
            add_generation_prompt=False,
        )

        with torch.no_grad():
            outputs = self._model(
                **inputs,
                output_hidden_states=True,
            )

        attention_mask = inputs.get("attention_mask")
        hidden_states = outputs.hidden_states
        if layer_indices is None:
            layer_indices = list(range(len(hidden_states)))

        results: list[LayerwiseStates] = []
        batch_size = hidden_states[0].shape[0]
        for batch_idx in range(batch_size):
            seq_len = int(attention_mask[batch_idx].sum().item()) if attention_mask is not None else None
            states_dict: dict[int, np.ndarray] = {}
            for idx in layer_indices:
                tensor = hidden_states[idx][batch_idx]
                if seq_len is not None:
                    tensor = tensor[:seq_len]
                tensor = subsample_hidden_state_tokens(tensor)
                if torch is not None and isinstance(tensor, torch.Tensor):
                    tensor = tensor.detach()
                    if tensor.dtype == torch.bfloat16:
                        tensor = tensor.to(torch.float32)
                    tensor = tensor.cpu().numpy()
                states_dict[idx] = tensor
            results.append(
                LayerwiseStates(
                    states=states_dict,
                    model_name=self.name,
                    metadata={"text": texts[batch_idx]},
                )
            )
        return results

    def predict_with_states(
        self,
        image: Image.Image,
        text_a: str,
        text_b: str,
    ) -> tuple[PredictionResult, LayerwiseStates, LayerwiseStates]:
        prediction = self.predict(image, text_a, text_b)
        states_a = self.extract_hidden_states(image, text_a)
        states_b = self.extract_hidden_states(image, text_b)
        return prediction, states_a, states_b

    def _predict_minicpm(
        self,
        image: Image.Image,
        text_a: str,
        text_b: str,
    ) -> PredictionResult:
        """MiniCPM-o uses a custom chat API rather than processor.generate()."""
        prompt = self._build_prompt(image, text_a, text_b)
        msgs = [{"role": "user", "content": [image, prompt]}]
        response = self._model.chat(
            image=None,
            msgs=msgs,
            tokenizer=self._tokenizer,
            sampling=False,
            max_new_tokens=self.max_new_tokens,
        )
        if isinstance(response, tuple):
            response = response[0]
        response_text = str(response).strip()
        chosen = self._parse_choice(response_text)
        return PredictionResult(
            chosen=chosen,
            confidence=None,
            raw_response=response_text,
        )

    def _predict_internvl3(
        self,
        image: Image.Image,
        text_a: str,
        text_b: str,
        ) -> PredictionResult:
        """InternVL3 uses a custom chat API with pixel_values inputs."""
        prompt = self._build_prompt(image, text_a, text_b)
        pixel_values = self._prepare_internvl3_pixel_values(image)

        if hasattr(pixel_values, "to"):
            target_device = getattr(self._model, "device", None)
            target_dtype = getattr(self._model, "dtype", None)
            if target_device is not None:
                pixel_values = pixel_values.to(target_device)
            if target_dtype is not None and getattr(pixel_values, "dtype", None) is not None:
                try:
                    pixel_values = pixel_values.to(dtype=target_dtype)
                except Exception:
                    pass

        generation_config = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
        }
        response = self._model.chat(
            self._tokenizer,
            pixel_values,
            prompt,
            generation_config,
        )
        if isinstance(response, tuple):
            response = response[0]
        response_text = str(response).strip()
        chosen = self._parse_choice(response_text)
        return PredictionResult(
            chosen=chosen,
            confidence=None,
            raw_response=response_text,
        )

    def _prepare_internvl3_pixel_values(self, image: Image.Image) -> Any:
        """Build InternVL3 pixel tensors directly, following the model-card path."""
        if torch is None:
            raise RuntimeError("InternVL3 requires torch for pixel preprocessing")

        try:
            import torchvision.transforms as T
            from torchvision.transforms.functional import InterpolationMode
        except Exception as exc:
            raise RuntimeError(f"InternVL3 requires torchvision for pixel preprocessing: {exc}") from exc

        config = getattr(self._model, "config", None)
        image_size = None
        if config is not None:
            image_size = getattr(config, "force_image_size", None)
            if image_size is None:
                vision_config = getattr(config, "vision_config", None)
                image_size = getattr(vision_config, "image_size", None) if vision_config is not None else None
        if isinstance(image_size, (list, tuple)):
            image_size = image_size[0] if image_size else None
        image_size = int(image_size or 448)

        transform = T.Compose([
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        return transform(image).unsqueeze(0)
