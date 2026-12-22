"""Offline example. Requires Docker and the verified evaluation bundle."""
import argparse
from pathlib import Path

from foresight_science.dataset import archive, task_ids
from foresight_science.grader import IMAGE, grade, image_id

p = argparse.ArgumentParser()
p.add_argument("task")
p.add_argument("submission", type=Path)
p.add_argument("--data", type=Path, default=Path("data"))
p.add_argument("--image", default=IMAGE)
a = p.parse_args()
result = grade(archive(a.data), task_ids(a.task)[0], a.submission.read_bytes(), image_id(a.image))
print(result["outcome"], result["q"], result["eap"])
