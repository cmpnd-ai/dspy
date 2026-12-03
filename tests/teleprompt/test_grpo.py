import pytest

import dspy
from dspy import Example
from dspy.teleprompt.bootstrap_trace import FailedPrediction
from dspy.teleprompt.grpo import GRPO
from dspy.utils.dummies import DummyLM


def test_grpo_dataset_shuffler():
    dataset = [1, 2, 3]
    grpo = GRPO(
        num_dspy_examples_per_grpo_step=3,
        exclude_demos=True,
    )

    trainset_instances = []
    for i in range(4):
        trainset_instances.append(grpo.select_training_sample_and_update_shuffled_trainset(dataset, i))
        assert len(trainset_instances[-1]) == 3
        assert set(trainset_instances[-1]) == set(dataset)


def test_grpo_dataset_shuffler_with_num_ex_per_step_less_dataset():
    dataset = [1, 2, 3]
    grpo = GRPO(
        num_dspy_examples_per_grpo_step=2,
        exclude_demos=True,
    )

    trainset_instances = []
    for i in range(15):
        trainset_instances.append(grpo.select_training_sample_and_update_shuffled_trainset(dataset, i))
        assert len(trainset_instances[-1]) == 2

    from collections import Counter

    counter = Counter()
    for instance in trainset_instances:
        counter.update(instance)

    assert len(counter) == 3
    for i in counter:
        assert counter[i] == 10


def test_grpo_dataset_shuffler_with_num_ex_per_step_greater_dataset():
    dataset = [1, 2, 3]
    grpo = GRPO(
        num_dspy_examples_per_grpo_step=5,
        exclude_demos=True,
    )

    trainset_instances = []
    for i in range(6):
        trainset_instances.append(grpo.select_training_sample_and_update_shuffled_trainset(dataset, i))
        assert len(trainset_instances[-1]) == 5

    from collections import Counter

    counter = Counter()
    for instance in trainset_instances:
        counter.update(instance)

    assert len(counter) == 3
    for i in counter:
        assert counter[i] == 10


class _CaptureReinforceJob:
    """Minimal ``ReinforceJob`` stub that records training data passed to ``step``."""

    def __init__(self):
        self.captured_train_data = []

    def get_status(self):
        return {"pending_batch_ids": [0]}

    def step(self, train_data, train_data_format=None):
        self.captured_train_data.extend(train_data)

    def terminate(self):
        pass


def _rewards_from_captured_train_data(train_data):
    rewards = []
    for entry in train_data:
        for item in entry["group"]:
            rewards.append(item["reward"])
    return rewards


@pytest.mark.parametrize(
    "format_reward, expected_reward",
    [
        (0.0, 0.0),
        (-0.5, -0.5),
        (1.0, 1.0),
        (None, -1.0),
    ],
)
def test_grpo_preserves_failed_prediction_format_reward(format_reward, expected_reward, monkeypatch):
    """GRPO must preserve a ``FailedPrediction``'s explicit ``format_reward``
    (including a legitimately computed ``0.0``), not overwrite it with
    ``format_failure_score``.

    Regression test for the ``trace_instance[2].format_reward or self.format_failure_score``
    expression that treated ``0.0`` as falsy and replaced it with the worst
    penalty (default ``-1.0``).
    """
    adapter = dspy.JSONAdapter()
    student = dspy.Predict("question -> answer")
    lm = DummyLM([], adapter=adapter)
    student.set_lm(lm)

    fake_job = _CaptureReinforceJob()
    monkeypatch.setattr(DummyLM, "reinforce", lambda self, train_kwargs: fake_job, raising=False)

    failed_pred = FailedPrediction(completion_text="malformed output", format_reward=format_reward)
    predictor = student.predictors()[0]

    def fake_bootstrap_trace_data(**kwargs):
        return [
            {
                "example": Example(question="2+2?").with_inputs("question"),
                "prediction": failed_pred,
                "trace": [(predictor, {"question": "2+2?"}, failed_pred)],
                "example_ind": 0,
                "score": expected_reward,
            }
        ]

    monkeypatch.setattr("dspy.teleprompt.grpo.bootstrap_trace_data", fake_bootstrap_trace_data)

    grpo = GRPO(
        metric=lambda e, p, t=None: 1.0,
        adapter=adapter,
        exclude_demos=True,
        num_train_steps=1,
        num_rollouts_per_grpo_step=1,
        failure_score=1,
        format_failure_score=-1,
    )

    trainset = [Example(question="2+2?").with_inputs("question")]
    grpo.compile(student=student, trainset=trainset)

    rewards = _rewards_from_captured_train_data(fake_job.captured_train_data)
    assert rewards, "No training data was captured"
    assert all(r == expected_reward for r in rewards), (
        f"Expected reward {expected_reward} for format_reward={format_reward!r}, got {rewards}"
    )


def test_grpo_zero_format_reward_end_to_end(monkeypatch):
    """End-to-end: a bootstrapped ``FailedPrediction`` whose partial-credit
    interpolation lands on exactly ``0.0`` (here with GRPO defaults
    ``failure_score=0``, ``format_failure_score=-1`` and a cast-failure parse
    through ``JSONAdapter``) must be recorded in GRPO training data with reward
    ``0.0``, not ``-1.0``.

    This exercises the full ``bootstrap_trace_data`` -> GRPO training-data
    construction path and confirms the producer/consumer contract is
    consistent with ``tests/teleprompt/test_bootstrap_trace.py``.
    """
    adapter = dspy.JSONAdapter()
    lm = DummyLM([{"answer": "not a number"}], adapter=adapter)
    student = dspy.Predict("question -> answer: int")
    student.set_lm(lm)
    dspy.configure(adapter=adapter)

    fake_job = _CaptureReinforceJob()
    monkeypatch.setattr(DummyLM, "reinforce", lambda self, train_kwargs: fake_job, raising=False)

    grpo = GRPO(
        metric=lambda e, p, t=None: 1.0,
        adapter=adapter,
        exclude_demos=True,
        num_train_steps=1,
        num_rollouts_per_grpo_step=1,
        num_threads=1,
    )

    trainset = [Example(question="What is 2+2?").with_inputs("question")]
    grpo.compile(student=student, trainset=trainset)

    rewards = _rewards_from_captured_train_data(fake_job.captured_train_data)
    assert rewards, "No training data was captured"
    assert all(r == 0.0 for r in rewards), f"Expected reward 0.0 (partial credit interpolated to zero), got {rewards}"


def test_grpo_successful_prediction_reward_not_overwritten(monkeypatch):
    """GRPO must keep the sample score for a successfully-parsed prediction and
    not enter the ``FailedPrediction`` reward branch (no regression).
    """
    adapter = dspy.ChatAdapter(use_json_adapter_fallback=False)
    lm = DummyLM([{"answer": "4"}], adapter=adapter)
    student = dspy.Predict("question -> answer")
    student.set_lm(lm)
    dspy.configure(adapter=adapter)

    fake_job = _CaptureReinforceJob()
    monkeypatch.setattr(DummyLM, "reinforce", lambda self, train_kwargs: fake_job, raising=False)

    grpo = GRPO(
        metric=lambda e, p, t=None: 1.0,
        adapter=adapter,
        exclude_demos=True,
        num_train_steps=1,
        num_rollouts_per_grpo_step=1,
        num_threads=1,
    )

    trainset = [Example(question="2+2?").with_inputs("question")]
    grpo.compile(student=student, trainset=trainset)

    rewards = _rewards_from_captured_train_data(fake_job.captured_train_data)
    assert rewards, "No training data was captured"
    assert all(r == 1.0 for r in rewards), f"Expected reward 1.0 (successful prediction metric), got {rewards}"


if __name__ == "__main__":
    test_grpo_dataset_shuffler()
    test_grpo_dataset_shuffler_with_num_ex_per_step_less_dataset()
    test_grpo_dataset_shuffler_with_num_ex_per_step_greater_dataset()
    test_grpo_zero_format_reward_end_to_end()
    test_grpo_successful_prediction_reward_not_overwritten()
    print("All tests passed!")
