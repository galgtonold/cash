"""A C extension's type nobody readied yet is read as plain Python reads it.

numpy 1.26's f2py ``fortran`` type (behind ``scipy.optimize.minimize``,
``scipy.linalg``) reaches Python before ``PyType_Ready`` ran: ``type``'s
``__mro__`` descriptor gives None for it, where ``cls.__mro__`` readies the
type and gives ``(fortran, object)``. A statement whose names reached such
an object raised ``TypeError: 'NoneType' object is not iterable`` under
cash. The state is made here with ctypes on a throwaway class, in a child
process, so no installed numpy is needed.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

CHILD = textwrap.dedent(
    """
    import ctypes, gc
    from cash._type_memo import class_dict, class_mro, mro_of, namespace_of

    class Unready:
        marker = 1

    words = (ctypes.c_ssize_t * 64).from_address(id(Unready))
    namespace = next(r for r in gc.get_referents(Unready) if type(r) is dict and "marker" in r)
    mro_at = next(i for i in range(64) if words[i] == id(Unready.__mro__))
    dict_at = next(i for i in range(64) if words[i] == id(namespace))
    flags_at = next(i for i in range(64) if words[i] == Unready.__flags__)
    kept = (Unready.__mro__, namespace)
    words[mro_at] = 0
    words[dict_at] = 0
    words[flags_at] = Unready.__flags__ & ~(1 << 12)
    assert type.__dict__["__mro__"].__get__(Unready) is None, "the class must start unreadied"

    print(class_mro(Unready) == (Unready, object), class_dict(Unready) is not None)
    print(mro_of(Unready) == (Unready, object), namespace_of(Unready) is not None)
    """
)


def test_an_unreadied_class_gives_its_mro_and_namespace():
    out = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["True"] * 4
