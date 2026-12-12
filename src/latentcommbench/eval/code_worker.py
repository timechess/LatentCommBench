"""Executed inside bubblewrap, never in the model process."""

import json
import resource
import sys


def main():
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024**2, 8 * 1024**2))
    from evalplus.data.mbpp import mbpp_deserialize_inputs
    from evalplus.eval import PASS, untrusted_check
    from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
    from evalplus.gen.util import trusted_exec

    request = json.load(sys.stdin)
    problem, dataset = request["problem"], request["dataset"]
    passed = []
    for part in ("base", "plus"):
        inputs = problem[f"{part}_input"]
        if dataset == "mbpp":
            inputs = mbpp_deserialize_inputs(problem["task_id"], inputs)
        expected, timing = trusted_exec(
            problem["prompt"] + problem["canonical_solution"],
            inputs,
            problem["entry_point"],
            record_time=True,
            output_not_none=dataset == "mbpp"
            and problem["entry_point"] in MBPP_OUTPUT_NOT_NONE_TASKS,
        )
        status, _ = untrusted_check(
            dataset,
            request["solution"],
            inputs,
            problem["entry_point"],
            expected,
            problem["atol"],
            timing,
            fast_check=True,
        )
        passed.append(status == PASS)
    print(json.dumps({"pass@1": float(all(passed)), "base_pass@1": float(passed[0])}))


if __name__ == "__main__":
    main()
