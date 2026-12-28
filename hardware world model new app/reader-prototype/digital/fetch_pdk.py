"""Fetch only ICsprout55 7T RVT digital views into an external cache."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

PIN = "67fd9a90d631d7c6bacaf05307f252400e41a1c9"  # v1.10.103-r2
OWNER = "openecos-projects/icsprout55-pdk"
SOURCE = f"https://raw.githubusercontent.com/{OWNER}/{PIN}/"
RVT = "IP/STD_cell/ics55_LLSC_H7C_V1p10C100/ics55_LLSC_H7CR/"
VIEWS = {
    "prtech/techLEF/N551P6M_ecos.lef": "852fc5d102ac04d84f395c3eca2be10f4c92e1999055ffe8dae74598ce591bd5",
    RVT + "lef/ics55_LLSC_H7CR_ecos.lef": "68809cc10e730905f2362901e100a879e6248334bcd4babe7e5113abdb5ab88e",
    RVT + "verilog/ics55_LLSC_H7CR.v": "590cbc135ceadd6cbfa3f33ca434a6b01de2a1ca29f02be146ba901abbded66e",
}
ARCHIVE = "ics55_LLSC_H7CR_liberty.tar.bz2"
LIBS = {
    "liberty/ics55_LLSC_H7CR_typ_tt_1p2_25_nldm.lib": "0057c20f3d9c3deec735cb32e3f14bd26ba8e0fabd54fbaaff7c65ba6490de90",
    "liberty/ics55_LLSC_H7CR_ff_rcbest_1p32_m40_nldm.lib": "a90d2bba824e7a9ddf4807a993add44c48581b548d054c99f2b3c93733d97d95",
    "liberty/ics55_LLSC_H7CR_ss_rcworst_1p08_125_nldm.lib": "1cdf87c16d73ccdb0d39494d1223a9c58e2cd8cbfc4b4bc03c300a50ea1853a3",
}


def verified(path, digest):
    return path.is_file() and sha256(path.read_bytes()).hexdigest() == digest


def fetch(url, path, digest):
    if verified(path, digest):
        return
    tmp = path.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "600", url, "-o", str(tmp)], check=True)
    if not verified(tmp, digest):
        raise ValueError(f"Checksum mismatch on {path.name}")
    tmp.replace(path)


def prepare(root):
    if root.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Keep the PDK cache outside the git checkout")
    (root / "liberty").mkdir(exist_ok=True, parents=True)
    for name, digest in VIEWS.items():
        fetch(SOURCE + name, root / Path(name).name, digest)
    if not all(verified(root / name, digest) for name, digest in LIBS.items()):
        fetch(f"https://github.com/{OWNER}/releases/download/v1.10.103/{ARCHIVE}", root / ARCHIVE,
              "6c6b9c2102a7efd885558dd60892fdb6d2f9dad81a63ec872c06e398ab262fbf")
        with tarfile.open(root / ARCHIVE, mode="r|bz2") as archive:
            for member in archive:
                if member.name in LIBS and member.isfile():
                    with (root / member.name).open("wb") as output:
                        shutil.copyfileobj(archive.extractfile(member), output)
    for name, digest in LIBS.items():
        if not verified(root / name, digest):
            raise ValueError(f"Checksum mismatch on {name}")
    print("Verified technology and cell LEFs, functional Verilog and 3 NLDM corners")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
