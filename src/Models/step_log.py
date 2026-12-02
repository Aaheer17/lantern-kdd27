"""
Per-step record for the rule-vs-step test (hypotheses H1 and H2).

One JSON line per logged optimizer step. The CSV keeps epoch means, which
cannot be split into the four cells of the 2x2 table (promise kept / broken /
rescued / intended), so this file keeps each step separately.

Raw values only. Mismatch flags are computed in the analysis script:
    rule-safe for k :  dot_k = g_k . g_b > 0
    step-safe for k :  h_k   = g_k . dtheta / lr <= 0
"""
import json
import torch


class StepRecorder:
    def __init__(self, path: str, flush_every: int = 200):
        self.path = path
        self.flush_every = flush_every
        self._buf = []

    @torch.no_grad()
    def record(self, *, step, epoch, lr, g_d, g_a, g_b, dth_grad, rule_info=None):
        nd, na, nb = float(g_d.norm()), float(g_a.norm()), float(g_b.norm())
        dot_d = float(torch.dot(g_d, g_b))
        dot_a = float(torch.dot(g_a, g_b))
        rule_info = rule_info or {}
        self._buf.append({
            "step": int(step), "epoch": int(epoch), "lr": float(lr),
            "regime": rule_info.get("regime", "n/a"),     # full / decay / fallback / inactive / n/a
            "theta_deg": rule_info.get("theta_deg"),     # GradBlend conflict angle, None otherwise
            "dot_d": dot_d, "dot_a": dot_a,              # rule's promise for each loss
            "h_d": float(torch.dot(g_d, dth_grad)) / (lr + 1e-20),
            "h_a": float(torch.dot(g_a, dth_grad)) / (lr + 1e-20),
            "cos_bd": dot_d / (nd * nb + 1e-12),         # H2: margin for each loss
            "cos_ba": dot_a / (na * nb + 1e-12),
        })
        if len(self._buf) >= self.flush_every:
            self.flush()

    def flush(self):
        if not self._buf:
            return
        with open(self.path, "a") as f:
            for row in self._buf:
                f.write(json.dumps(row) + "\n")
        self._buf.clear()
