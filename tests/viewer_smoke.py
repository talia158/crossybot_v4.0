"""Exercise a full viewer session inside a dedicated PyAV process."""

import sys
from pathlib import Path

from crossybot.ui.viewer import Viewer

viewer = Viewer([Path(sys.argv[1])])
try:
    viewer.job.process.wait(timeout=45)
    viewer.poll()
    assert viewer.replay.world is not None
    for mode in ("world", "camera", "lanes", "screen"):
        viewer.view(mode)
        viewer.scrubber.set_val(117)
        assert viewer.preview.image.get_visible()
    viewer.shift.set_val(211)
    viewer.preview.rectangle = (65, 100, 40, 40)
    viewer.save()
    viewer.load(0)
    assert viewer.job is None
    assert viewer.shift.val == 211
    assert viewer.scrubber.val == 117
    assert viewer.preview.rectangle == [65, 100, 40, 40]
finally:
    viewer.close()
