"""Small file-safety tests. Optionally recompute the exact K graph in memory."""

import argparse
import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
from unittest import mock
import sys
import convert_electra as tool


def rejected(*args):
    with mock.patch.object(sys, "argv", ["convert_electra.py", *map(str, args)]):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                tool.main()
            except SystemExit as error:
                assert error.code == 2
            else:
                raise AssertionError("an invalid invocation was accepted")


def small_checks():
    payload = b"stand-in"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        output = folder / "result.onnx"
        source = folder / "model.onnx"
        source.write_bytes(b"short")
        rejected(source, output)
        rejected(output)
        rejected("--download", source, output)
        rejected(source, source)
        assert not output.exists()
        assert source.read_bytes() == b"short"
        with mock.patch.object(tool, "SIZE", len(payload)):
            try:
                tool.Conversion(payload)
            except ValueError:
                pass
            else:
                raise AssertionError("wrong source SHA-256 accepted")
        with mock.patch.multiple(
            tool, OUTPUT_BYTES=len(payload), OUTPUT_SHA256=hashlib.sha256(payload).hexdigest()
        ):
            try:
                tool.publish(output, payload[::-1])
            except ValueError:
                pass
            else:
                raise AssertionError("wrong output SHA-256 accepted")
            assert not output.exists()
            tool.publish(output, payload)
            assert output.read_bytes() == payload
            try:
                tool.publish(source, payload)
            except FileExistsError:
                pass
            else:
                raise AssertionError("existing file replaced")
            assert source.read_bytes() == b"short"
            link = folder / "link.onnx"
            link.symlink_to(folder / "absent.onnx")
            try:
                tool.publish(link, payload)
            except FileExistsError:
                pass
            else:
                raise AssertionError("symlink replaced")
            assert link.is_symlink() and not link.exists()
            assert sorted(folder.iterdir()) == sorted((source, output, link))
    print("Verified local paths, digests and exclusive publication.")


def exact():
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "checked.onnx"

        def in_memory(path, data):
            assert path == output
            assert len(data) == tool.OUTPUT_BYTES and tool.digest(data) == tool.OUTPUT_SHA256

        with mock.patch.object(sys, "argv", ["convert_electra.py", "--download", str(output)]):
            with mock.patch.object(tool, "publish", side_effect=in_memory) as sink:
                with contextlib.redirect_stdout(io.StringIO()):
                    tool.main()
                assert sink.call_count == 1
        assert not output.exists()
    print("Verified graph SHA-256 in memory.", tool.OUTPUT_SHA256)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true", help="load the pinned U8 and check conversion")
    args = p.parse_args()
    small_checks()
    if args.download:
        exact()
