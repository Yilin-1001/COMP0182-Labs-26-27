import pytest
import record


def test_topics_cover_the_required_ones():
    for challenge, robots in (("c1", ["tb_a"]), ("c2", ["tb_a", "tb_b", "tb_c"])):
        for video in (False, True):
            names = record.topics(challenge, robots, video)
            assert len(names) == len(set(names))
            assert set(record.required(challenge, robots, video)) <= set(names)
    assert not any("camera" in t for t in record.topics("c2", ["tb_a"]))
    assert "/clock" in record.topics("c1", ["tb_a"], sim=True)


def test_report_flags_a_silent_robot():
    topic = lambda name, n: {"topic_metadata": {"name": name}, "message_count": n}  # noqa: E731
    meta = {"rosbag2_bagfile_information": {"duration": {"nanoseconds": 2 * 10**9}, "message_count": 10,
            "topics_with_message_count": [topic("/tf", 10), topic("/tb_a/scan", 0)]}}
    text, missing = record.report(meta, ["/tf", "/tb_a/scan", "/tb_b/scan"])
    assert missing == ["/tb_a/scan", "/tb_b/scan"]
    assert "5.0 Hz" in text and text.count("MISSING") == 2


@pytest.mark.parametrize("argv", [["c1", "x", "--robots", "tb_a", "tb_b"], ["c2", "a b", "--robots", "tb_a"],
                                  ["c2", "x", "--robots", "a"]])
def test_reject_bad_arguments(argv):
    with pytest.raises(SystemExit):
        record.options(argv)
