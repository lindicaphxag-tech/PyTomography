# Loading SPECT DICOM series

```python
import pytomography
from pytomography.io.SPECT import dicom_series

data, meta = dicom_series("path/to/series")
print(data.shape, meta[0].energy_window, meta[0].detector_head)
```

Frames are ordered by `FrameReferenceTime`; per-frame energy window and detector
head survive the read. The fixture in the test suite is generated synthetically,
so no patient data is stored in the repository.
