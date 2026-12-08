# Release validation

Run these commands from the repository root:

```bash
python -m pytest -q
python experiments/behavior/margins_and_prediction.py --selftest
python experiments/projected_controls/check_observer.py "$PWD"
python release_tools/verify_archived_results.py
```

All 36 unit tests passed on CPU. The follow-up self-tests checked eligibility, cluster splitting, weighted ranks and intervention-hook behavior. The scalar verifier reproduced the five main structural cells, the newer checkpoints’ clustered intervals, the slot and margin correlations, timing means and random-direction averages.

The three newer-checkpoint preparation commands reproduced the frozen 1,000 SugarCrepe and 800 Winoground inputs per checkpoint. Reanalysis of the original Gemma-3 intervention trials reproduced all 48 rows in the full-cohort and fresh-correct reference table, including both order-specific estimates. The Gemma4 control preparation produced 10,800 source/control mappings across blank images and five shuffled-image seeds. Each shuffle preserved the source IDs and assigned a different target image to every input. These are offline validation results. GPU inference and hardware timing were not rerun for packaging.
