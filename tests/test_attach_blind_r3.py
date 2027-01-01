from test_attach_review141_helpers_independent import Box, PARTS, check, part, plan, put, step


def test_grok_loop(tmp_path):
    box = Box(tmp_path)
    link = box.home / ".grok"
    link.symlink_to(link.name)
    report, proposed = check(box), plan(box)
    for key in PARTS:
        assert part(report, "grok", key) == {
            "state": "unreadable", "why": "link-loop", "paths": [str(link)], "missing": []
        }
        assert step(proposed, "grok", key) is None
        assert {
            "harness": "grok", "part": key, "why": "link-loop", "path": str(link)
        } in proposed["not_planned"]


def test_grok_finite(tmp_path):
    box = Box(tmp_path)
    put(box.home / "target/config.toml", "[mcp_servers.kindex]\n")
    (box.home / ".grok").symlink_to("target")
    report, proposed = check(box), plan(box)
    assert part(report, "grok", "mcp")["state"] == "present"
    assert step(proposed, "grok", "mcp") is None
    assert step(proposed, "grok", "hooks")
    assert step(proposed, "grok", "instructions")


def test_grok_nested_sibling_cycle(tmp_path):
    box = Box(tmp_path)
    base = box.home / ".grok"
    base.mkdir()
    (base / "rules").symlink_to("hooks")
    (base / "hooks").symlink_to("rules")
    report, proposed = check(box), plan(box)
    for key in ("hooks", "instructions"):
        assert part(report, "grok", key)["why"] == "not-parsed"
        assert step(proposed, "grok", key) is None
    assert step(proposed, "grok", "mcp")
