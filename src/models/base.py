"""Abstract base model interface for white-box and black-box evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from PIL import Image

from src.utils.hidden_states import LayerwiseStates


@dataclass
class PredictionResult:
    """Result of a model prediction on a stress sample.

    Attributes:
        chosen: which text was selected ("agree" or "stress").
        confidence: model's confidence in the choice (0-1), if available.
        logits: raw logits/probabilities, if available.
        raw_response: full raw response from the model.
    """

    chosen: Literal["agree", "stress"]
    confidence: float | None = None
    logits: dict[str, float] | None = None
    raw_response: Any = None


class BaseModel(ABC):
    """Abstract base class for all model wrappers.

    Subclasses must implement `predict`. White-box models should also
    implement `extract_hidden_states`.
    """

    def __init__(
        self,
        name: str,
        family: str,
        size: str,
        track: Literal["whitebox", "blackbox"],
        prediction_mode: Literal["generate", "score"] = "generate",
    ):
        self.name = name
        self.family = family
        self.size = size
        self.track = track
        self.prediction_mode = prediction_mode

    @property
    def is_whitebox(self) -> bool:
        return self.track == "whitebox"

    @abstractmethod
    def predict(
        self,
        image: Image.Image,
        text_a: str,
        text_b: str,
    ) -> PredictionResult:
        """Given an image and two candidate texts, predict which matches better.

        Args:
            image: input image.
            text_a: first candidate caption (the "agree" text in our setup).
            text_b: second candidate caption (the "stress" text in our setup).

        Returns:
            PredictionResult with the model's choice and confidence.
        """
        ...

    def predict_batch(
        self,
        images: list[Image.Image],
        texts_a: list[str],
        texts_b: list[str],
    ) -> list[PredictionResult]:
        """Batch variant of ``predict``.

        Subclasses can override this for efficient batched inference. The
        default implementation preserves behavior by looping per sample.
        """
        return [
            self.predict(image, text_a, text_b)
            for image, text_a, text_b in zip(images, texts_a, texts_b, strict=True)
        ]

    def extract_hidden_states(
        self,
        image: Image.Image,
        text: str,
        layer_indices: list[int] | None = None,
    ) -> LayerwiseStates:
        """Extract layerwise hidden states for a given image-text input.

        Only available for white-box models. Black-box models raise NotImplementedError.

        Args:
            image: input image.
            text: input text.
            layer_indices: specific layers to extract. None = all.

        Returns:
            LayerwiseStates container.
        """
        raise NotImplementedError(
            f"Hidden state extraction not available for {self.track} model {self.name}"
        )

    def extract_hidden_states_batch(
        self,
        images: list[Image.Image],
        texts: list[str],
        layer_indices: list[int] | None = None,
    ) -> list[LayerwiseStates]:
        """Batch variant of ``extract_hidden_states``.

        White-box models may override this for efficiency. The default behavior
        preserves correctness by looping per sample.
        """
        return [
            self.extract_hidden_states(image, text, layer_indices)
            for image, text in zip(images, texts, strict=True)
        ]

    def predict_with_states(
        self,
        image: Image.Image,
        text_a: str,
        text_b: str,
    ) -> tuple[PredictionResult, LayerwiseStates, LayerwiseStates]:
        """Predict and simultaneously extract hidden states for both inputs.

        Returns:
            Tuple of (prediction, states_for_text_a, states_for_text_b).
        """
        raise NotImplementedError(
            f"Joint prediction + state extraction not available for {self.name}"
        )

    @abstractmethod
    def load(self) -> None:
        """Load model weights / initialize API client."""
        ...

    def unload(self) -> None:
        """Release model resources (optional)."""
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, family={self.family!r}, size={self.size!r})"
