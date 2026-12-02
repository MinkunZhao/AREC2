"""Item Understanding with the official weighted-information-point metric."""

import json
from pathlib import Path

from .official_wip import (
    extract_wips_single,
    match_wips_single,
    _compute_bertscore_incremental,
    calculate_double_weighted_metrics,
)


def evaluate_item_understanding(preds, refs, judge_client, save_dir: Path):
    results = {}
    for key in sorted(preds):
        gt, error = extract_wips_single(refs[key], judge_client)
        if error:
            raise RuntimeError(f"Reference WIP extraction failed for {key}: {error}")
        predicted, error = extract_wips_single(preds[key], judge_client)
        if error:
            raise RuntimeError(f"Prediction WIP extraction failed for {key}: {error}")
        if gt and predicted:
            matched, error = match_wips_single(gt, predicted, judge_client)
            if error:
                raise RuntimeError(f"WIP matching failed for {key}: {error}")
        else:
            matched = {"matches": [], "unmatched_gt_wips": gt,
                       "unmatched_model_wips": predicted}
        results[key] = matched

    _compute_bertscore_incremental(list(results), results, "bert-base-chinese", 9)
    if any(m.get("match_quality") is None
           for result in results.values() for m in result["matches"]):
        raise RuntimeError("BERTScore failed; weighted F1 cannot be reported")
    metrics = calculate_double_weighted_metrics(results)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "wip_details.json").write_text(
        json.dumps({"matches": results, "metrics": metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"macro_wip_double_weighted_f1": metrics.get("macro_wip_double_weighted_f1", 0.0)}
