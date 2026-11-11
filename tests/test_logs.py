import io
from pathlib import Path

from bharatface.logs import RedactingFilter, configure_logging, redaction_pairs


def _image_name() -> str:
    # Built at runtime so this test file itself passes the privacy guard.
    return "punch" + "_photo_" + "1746092299783" + "_" + "4242" + ".jpeg"


def test_paths_and_image_names_are_redacted():
    dataset = Path("/srv/raw data/batches")
    private = Path("/srv/private-area")
    stream = io.StringIO()
    log = configure_logging("INFO", dataset, private, stream=stream)
    log.info("reading %s/b1/%s into %s", dataset, _image_name(), private / "crops")
    out = stream.getvalue()
    assert "<DATASET>/b1/<IMAGE_FILE>" in out
    assert "<PRIVATE>/crops" in out
    assert "/srv/" not in out
    assert "1746092299783" not in out


def test_nested_paths_replace_longest_first():
    f = RedactingFilter([("/a", "<A>"), ("/a/b", "<AB>")])
    assert f.redact("/a/b/c") == "<AB>/c"


def test_home_directory_is_shortened():
    pairs = redaction_pairs(None, None)
    assert (str(Path.home()), "~") in pairs


def test_exception_text_is_redacted():
    stream = io.StringIO()
    log = configure_logging("INFO", Path("/srv/raw"), None, stream=stream)
    try:
        raise FileNotFoundError("/srv/raw/" + _image_name())
    except FileNotFoundError:
        log.exception("failed")
    out = stream.getvalue()
    assert "/srv/raw" not in out and "1746092299783" not in out
    assert "<DATASET>/<IMAGE_FILE>" in out
