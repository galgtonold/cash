"""An instance holding one object twice keys apart from one holding an
equal copy, also when the copy is what a hit handed back.

nilearn's ``NiftiMasker.fit`` keeps the mask in ``_reporting_data`` and then
binds ``mask_img_ = resample_img(mask_img_, copy=False)``, which returns its
argument when nothing needs resampling. In the run that computes it both
attributes are one image; a hit, in a later process, hands back an
unpickled copy (CACHE-RESULT-SHARED says so), and the two are equal images.
A method bound to such an instance is keyed apart in the two processes:
code that writes through one attribute and reads the other sees different
data, so the entry of the first process must not serve the second.
"""

from __future__ import annotations

import copy
import warnings

from cash import Cash


class Mask:
    def __init__(self, voxels):
        self.voxels = voxels


def resample(img, copy=False):
    return img


class Masker:
    def fit(self, img, cache):
        self.report = {"mask": img}
        self.mask = cache.cache(resample)(img)
        return self

    def blanked_report(self):
        """What the report shows once the mask is blanked, on a copy of
        this masker as it stands."""
        twin = copy.deepcopy(self)
        twin.mask.voxels = [0] * len(twin.mask.voxels)
        return list(twin.report["mask"].voxels)


def _cache(tmp_path):
    return Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)


def test_a_hit_that_unshares_the_instance_s_attributes_does_not_serve_the_shared_one(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = _cache(tmp_path)
        masker = Masker().fit(Mask([1, 1, 0]), first)
        assert masker.mask is masker.report["mask"]
        assert first.cache(masker.blanked_report)() == [0, 0, 0]

        second = _cache(tmp_path)
        again = Masker().fit(Mask([1, 1, 0]), second)
        assert again.mask is not again.report["mask"]  # the hit's copy
        blanked = second.cache(again.blanked_report)
        assert blanked() == [1, 1, 0]
        assert blanked.cache_info()["hits"] == 0
        assert blanked() == [1, 1, 0]
        assert blanked.cache_info()["hits"] == 1


def test_the_same_sharing_in_a_new_process_hits(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = _cache(tmp_path)
        masker = Masker().fit(Mask([1, 1, 0]), first)
        masker.report = {"mask": masker.mask}
        assert first.cache(masker.blanked_report)() == [0, 0, 0]

        second = _cache(tmp_path)
        again = Masker().fit(Mask([1, 1, 0]), second)
        again.report = {"mask": again.mask}
        blanked = second.cache(again.blanked_report)
        assert blanked() == [0, 0, 0]
        assert blanked.cache_info()["hits"] == 1
