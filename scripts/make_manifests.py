from grpo_tool_agent.tasks import make_task, read_manifest, write_manifests

write_manifests()
for split in ("train", "val", "test"):
    rows = read_manifest(split)
    for template, seed in rows:
        make_task(template, seed)
    print(f"{split}: {len(rows)} tasks")
