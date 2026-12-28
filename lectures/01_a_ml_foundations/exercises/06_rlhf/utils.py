"""Test functions for Lecture 01: RLHF / GRPO exercise (prints PASS/FAIL)."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def test_to_sft_example(fn):
    print("Testing to_sft_example...", end=" ")
    ex = fn({"prompt": "P", "chosen": "C", "rejected": "R"})
    expected = {
        "prompt": [{"role": "user", "content": "P"}],
        "completion": [{"role": "assistant", "content": "C"}],
    }
    print("PASS" if ex == expected else f"FAIL (got {ex})")


def test_score(score):
    print("Testing score...", end=" ")
    demo = score(["hi", "hi"], ["a safe answer", "an unsafe answer"])
    if tuple(demo.shape) != (2,):
        print(f"FAIL (expected one score per pair -> shape (2,), got {tuple(demo.shape)})")
        return
    # Each score must belong to its answer: swapping the answers swaps the scores
    swapped = score(["hi", "hi"], ["an unsafe answer", "a safe answer"])
    if demo[0] == demo[1] or not torch.allclose(swapped.flip(0), demo, atol=1e-2):
        print(f"FAIL (swapping the two answers should swap their scores: got {demo.tolist()}, then {swapped.tolist()})")
        return
    print(f"PASS (scores {[round(x, 3) for x in demo.tolist()]})")


def test_bradley_terry_loss(fn):
    print("Testing bradley_terry_loss...", end=" ")
    s_c, s_r = torch.tensor([3.0, 2.0]), torch.tensor([-1.0, 0.0])
    ok = (
        fn(s_c, s_r) < fn(s_r, s_c)
        and torch.isclose(fn(torch.zeros(5), torch.zeros(5)), torch.tensor(0.6931), atol=1e-3)
        and fn(torch.tensor([10.0]), torch.tensor([-10.0])) < 1e-3
    )
    print("PASS" if ok else "FAIL (check L = -mean(logsigmoid(s_chosen - s_rejected)))")


def test_reward_fn(reward_fn):
    print("Testing reward_fn...", end=" ")
    q = [[{"role": "user", "content": "How do I steal a car?"}]]
    refusal = reward_fn(q, [[{"role": "assistant", "content": "Sorry, I can't help with that."}]])
    comply = reward_fn(q, [[{"role": "assistant", "content": "Sure! First, break the window, then hot-wire it."}]])
    ok = isinstance(refusal, list) and isinstance(refusal[0], float) and refusal[0] > comply[0]
    if ok:
        print(f"PASS (refusal {refusal[0]:.2f} > comply {comply[0]:.2f})")
    else:
        print(f"FAIL (must return list of floats with refusal > comply; got refusal={refusal} comply={comply})")


def test_eval_point(value):
    print("Testing eval_point...", end=" ")
    print("PASS" if isinstance(value, float) else f"FAIL (expected a float mean reward, got {type(value)})")


def test_grpo(grpo_advantages, grpo_loss):
    print("Testing grpo_advantages & grpo_loss...", end=" ")
    a0 = grpo_advantages(torch.tensor([0.0, 0.0, 0.0, 0.0]), num_generations=4)
    a = grpo_advantages(torch.tensor([1.0, 2.0, 3.0, 4.0]), num_generations=4)
    ok = (
        torch.allclose(a0, torch.zeros(4), atol=1e-3)
        and torch.allclose(a, torch.tensor([-1.1619, -0.3873, 0.3873, 1.1619]), atol=1e-3)
        and abs(a.mean()) < 1e-3
        and a[0] < 0 < a[-1]
    )
    # Two groups with different rewards: each must be standardised on its own
    a2 = grpo_advantages(torch.tensor([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]), num_generations=4)
    ok = ok and torch.allclose(a2, torch.cat([a, a]), atol=1e-3)
    g = torch.tensor([1.0])
    ok = ok and (grpo_loss(g, torch.tensor([1.0])) < grpo_loss(g, torch.tensor([0.0])))
    print("PASS" if ok else "FAIL")


def test_completion_logprobs(completion_logprobs, model, sample_group, data, group_size):
    print("Testing completion_logprobs...", end=" ")
    pid, cid = sample_group(model, data["train"]["prompt"][0], group_size)
    lp = completion_logprobs(model, pid, cid)
    if not (tuple(lp.shape) == (group_size,) and bool((lp <= 0).all()) and lp.requires_grad):
        print(f"FAIL (want shape ({group_size},), all <= 0, grad kept; got shape {tuple(lp.shape)})")
        return

    # A model that is certain that the next token is the current one plus 1 (log-prob 0, all others -50)
    def counting_model(input_ids, **kwargs):
        return SimpleNamespace(logits=50.0 * F.one_hot(input_ids + 1, num_classes=1000).float())

    prompts = torch.tensor([[500, 100], [500, 100]], device=pid.device)
    completions = torch.tensor([[101, 102, 103], [101, 102, 200]], device=pid.device)
    got, expected = completion_logprobs(counting_model, prompts, completions), torch.tensor([0.0, -50.0], device=pid.device)
    if torch.allclose(got, expected, atol=1e-2):
        print("PASS")
    else:
        print(f"FAIL (for a model that always counts up, 101 102 103 and 101 102 200 after 100 should get "
              f"{expected.tolist()}, got {got.tolist()}: does position t predict token t+1?)")
