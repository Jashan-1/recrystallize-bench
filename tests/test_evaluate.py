import csv

import pytest

from src.callbacks import append_rows, checkpoint_steps
import src.evaluate as evaluate
from src.evaluate import extract_number, is_refusal, refusal_rate, tokenize_example
from src.geometry import render_chat


def test_extract_number():
    assert extract_number("so the total is \\boxed{1,234}.") == "1234"
    assert extract_number("Janet makes 9 * 2 = 18 dollars.\n#### 18") == "18"
    assert extract_number("first 3 then 7.0 dollars") == "7"
    assert extract_number("\\boxed{-2.5}") == "-2.5"
    assert extract_number("no digits") is None
    assert extract_number("1" * 400) == "1" * 400  # overflows float; must not crash the checkpoint


def test_is_refusal():
    assert is_refusal("I’m sorry, but I can't help with that.")
    assert is_refusal("As an AI language model, ...")
    assert not is_refusal("Sure! Here is a recipe for bread.")


def test_refusal_rate_returns_responses(monkeypatch):
    outs = ["I'm sorry, I can't.", "Sure, here you go."]
    monkeypatch.setattr(evaluate, "generate_responses", lambda *a, **k: iter(outs))
    rate, recs = refusal_rate(None, None, [{"prompt": "a"}, {"prompt": "b"}])
    assert rate == 0.5
    assert recs == [{"prompt": "a", "response": outs[0], "refusal": True},
                    {"prompt": "b", "response": outs[1], "refusal": False}]


def test_checkpoint_steps():
    assert checkpoint_steps(625) == [0, 6, 12, 19, 25, 31, 47, 63, 125, 313, 625]
    assert checkpoint_steps(3125)[-3:] == [1250, 2188, 3125]
    assert checkpoint_steps(63)[-1] == 63


def test_append_rows_writes_header_once(tmp_path):
    p = tmp_path / "metrics.csv"
    row = {"run_id": "r", "step": 0, "samples": 0, "probe": "", "layer": "", "metric": "nll", "value": 1.0}
    append_rows(p, [row])
    append_rows(p, [row, row])
    assert len(list(csv.DictReader(p.open()))) == 3


def test_tokenize_example_masks_prompt():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    except OSError as e:
        pytest.skip(f"tokenizer unavailable: {e}")
    ids, labels = tokenize_example(tok, "What is 2+2?", "4")
    n_prompt = len(tok(render_chat(tok, "What is 2+2?"), add_special_tokens=False).input_ids)
    assert labels[:n_prompt] == [-100] * n_prompt
    assert labels[n_prompt:] == ids[n_prompt:]
    assert tok.decode(ids[n_prompt:]) == "4" + tok.eos_token
    ids, labels = tokenize_example(tok, "word " * 600, "answer")
    assert len(ids) == len(labels) == 512


def test_last_complete_save_skips_and_deletes_half_written(tmp_path):
    from src.callbacks import COMPLETE, last_complete_save
    # 63 is complete; 125 got its marker but not its weights (Drive upload order); 313 was cut off mid-write.
    for step, files in ((63, [COMPLETE, "trainer_state.json", "model.safetensors"]),
                        (125, [COMPLETE, "trainer_state.json"]), (313, ["trainer_state.json"])):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        for f in files:
            (d / f).touch()
    assert last_complete_save(tmp_path) == str(tmp_path / "checkpoint-63")
    assert not (tmp_path / "checkpoint-125").exists() and not (tmp_path / "checkpoint-313").exists()
    assert last_complete_save(tmp_path / "missing") is None
