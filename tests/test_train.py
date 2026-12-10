from pathlib import Path
import yaml

from train import get_lr, train


def test_cosine_lr_schedule() -> None:
    lr0 = get_lr(0, warmup_steps=10, max_steps=100, max_lr=1e-3, min_lr=1e-4)
    lr9 = get_lr(9, warmup_steps=10, max_steps=100, max_lr=1e-3, min_lr=1e-4)
    lr100 = get_lr(100, warmup_steps=10, max_steps=100, max_lr=1e-3, min_lr=1e-4)
    assert abs(lr0 - 1e-4) < 1e-9
    assert abs(lr9 - 1e-3) < 1e-9
    assert abs(lr100 - 1e-4) < 1e-9


def test_short_training_run_and_resume(tmp_path: Path) -> None:
    cfg = yaml.safe_load(Path("config_tiny.yaml").read_text(encoding="utf-8"))
    cfg["model"]["n_layers"] = 2
    cfg["model"]["d_model"] = 64
    cfg["model"]["n_heads"] = 4
    cfg["model"]["head_dim"] = 16
    cfg["model"]["d_ff"] = 192
    cfg["model"]["context_length"] = 64
    cfg["training"]["batch_size"] = 4
    cfg["training"]["grad_accum_steps"] = 1
    cfg["training"]["max_steps"] = 6
    cfg["training"]["log_interval"] = 2
    cfg["training"]["eval_interval"] = 3
    cfg["training"]["eval_iters"] = 2
    cfg["training"]["checkpoint_interval"] = 3
    cfg["training"]["checkpoint_dir"] = str(tmp_path / "ckpts")

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    res1 = train(config_path=cfg_path, max_steps_override=3)
    assert res1["step"] == 3
    ckpt_latest = tmp_path / "ckpts" / "ckpt_latest.pt"
    assert ckpt_latest.is_file()

    res2 = train(config_path=cfg_path, resume_path=ckpt_latest, max_steps_override=6)
    assert res2["step"] == 6
