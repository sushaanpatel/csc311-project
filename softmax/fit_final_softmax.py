"""Final fit on train+validation respondents (NOT run yet). Never touches internal-test ids."""
import json

from softmax.export_softmax import fit_and_export

cfg = json.load(open("softmax/results/softmax_best_config.json"))
ids = [int(i) for f in ("train", "val") for i in open(f"splits/split_{f}_ids.txt").read().split()]
assert len(ids) == 246  # 246 respondents x 3 rows = 738
fit_and_export(ids, cfg, "softmax/artifacts/softmax_final_params.npz")
