from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

# Standard Original Xbox retail HDD partition offsets (bytes)
XBOX_PARTITIONS: dict[str, tuple[int, int | None]] = {
    "X": (0x00080000, 0x2EE00000),
    "Y": (0x2EE80000, 0x2EE00000),
    "Z": (0x5DC80000, 0x2EE00000),
    "C": (0x8CA80000, 0x1F400000),
    "E": (0xABE80000, None),  # Sized dynamically up to retail 0x131F00000 or disk end
}

RETAIL_E_MAX_SIZE = 0x131F00000
FATX_HEADER_SIZE = 0x1000
FATX_SECTOR_SIZE = 0x200
FATX_DIRENT_SIZE = 0x40
FATX_ATTR_DIRECTORY = 0x10


class DiskImage:
    size: int

    def read_at(self, offset: int, length: int) -> bytes:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> DiskImage:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class RawImage(DiskImage):
    def __init__(self, f: BinaryIO) -> None:
        self._f = f
        f.seek(0, os.SEEK_END)
        self.size = f.tell()

    def read_at(self, offset: int, length: int) -> bytes:
        if offset < 0 or length <= 0:
            return b""
        self._f.seek(offset)
        data = self._f.read(length)
        if len(data) < length:
            data += b"\x00" * (length - len(data))
        return data

    def close(self) -> None:
        self._f.close()


class Qcow2Image(DiskImage):
    """Pure-Python read-only QCOW2 (v2/v3, standard & zlib-compressed clusters) reader."""

    def __init__(self, f: BinaryIO) -> None:
        self._f = f
        f.seek(0)
        hdr = f.read(72)
        if len(hdr) < 72:
            raise ValueError("Truncated QCOW2 header")

        (
            magic,
            version,
            backing_offset,
            backing_size,
            cluster_bits,
            disk_size,
            crypt_method,
            l1_size,
            l1_table_offset,
        ) = struct.unpack_from(">4sIQIIQIIQ", hdr, 0)

        if magic != b"QFI\xfb":
            raise ValueError("Not a QCOW2 image")
        if version not in (2, 3):
            raise ValueError(f"Unsupported QCOW2 version: {version}")
        if crypt_method != 0:
            raise ValueError("Encrypted QCOW2 images are not supported")
        if backing_offset != 0 and backing_size != 0:
            raise ValueError("QCOW2 images with external backing files are not supported")

        self.size = disk_size
        self._cluster_bits = cluster_bits
        self._cluster_size = 1 << cluster_bits
        self._l2_bits = cluster_bits - 3
        self._l2_entries = 1 << self._l2_bits
        self._csize_shift = 62 - (cluster_bits - 8)
        self._csize_mask = (1 << (cluster_bits - 8)) - 1
        self._coffset_mask = (1 << self._csize_shift) - 1

        f.seek(l1_table_offset)
        l1_raw = f.read(l1_size * 8)
        self._l1 = struct.unpack(f">{l1_size}Q", l1_raw)
        self._l2_cache: dict[int, tuple[int, ...]] = {}
        self._zero_cluster = b"\x00" * self._cluster_size

    def _get_l2(self, l2_offset: int) -> tuple[int, ...]:
        cached = self._l2_cache.get(l2_offset)
        if cached is not None:
            return cached
        self._f.seek(l2_offset)
        raw = self._f.read(self._cluster_size)
        table = struct.unpack(f">{self._l2_entries}Q", raw)
        if len(self._l2_cache) > 64:
            self._l2_cache.clear()
        self._l2_cache[l2_offset] = table
        return table

    def _read_cluster(self, cluster_index: int) -> bytes:
        l1_idx = cluster_index >> self._l2_bits
        l2_idx = cluster_index & (self._l2_entries - 1)
        if l1_idx >= len(self._l1):
            return self._zero_cluster

        l2_offset = self._l1[l1_idx] & 0x00FFFFFFFFFFFE00
        if l2_offset == 0:
            return self._zero_cluster

        entry = self._get_l2(l2_offset)[l2_idx]
        if entry == 0:
            return self._zero_cluster

        if entry & (1 << 62):  # Compressed cluster
            coffset = entry & self._coffset_mask
            nb_csectors = ((entry >> self._csize_shift) & self._csize_mask) + 1
            read_len = nb_csectors * 512 - (coffset & 511)
            self._f.seek(coffset)
            comp = self._f.read(read_len)
            data = zlib.decompress(comp, -15)
            if len(data) < self._cluster_size:
                data += b"\x00" * (self._cluster_size - len(data))
            return data[: self._cluster_size]

        # Standard cluster
        if entry & 1:  # Explicit all-zero cluster flag (QCOW2 v3)
            return self._zero_cluster
        host_offset = entry & 0x00FFFFFFFFFFFE00
        if host_offset == 0:
            return self._zero_cluster
        self._f.seek(host_offset)
        data = self._f.read(self._cluster_size)
        if len(data) < self._cluster_size:
            data += b"\x00" * (self._cluster_size - len(data))
        return data

    def read_at(self, offset: int, length: int) -> bytes:
        if offset < 0 or length <= 0:
            return b""
        out = bytearray()
        remaining = length
        pos = offset
        while remaining > 0:
            c_idx = pos >> self._cluster_bits
            c_off = pos & (self._cluster_size - 1)
            take = min(remaining, self._cluster_size - c_off)
            cluster = self._read_cluster(c_idx)
            out.extend(cluster[c_off : c_off + take])
            pos += take
            remaining -= take
        return bytes(out)

    def close(self) -> None:
        self._f.close()


def open_disk_image(path: str | os.PathLike[str]) -> DiskImage:
    p = Path(path)
    f = p.open("rb")
    magic = f.read(4)
    f.seek(0)
    if magic == b"QFI\xfb":
        return Qcow2Image(f)
    return RawImage(f)


@dataclass(slots=True)
class FatxEntry:
    name: str
    is_dir: bool
    first_cluster: int
    size: int


class FatxPartition:
    """Read-only Original Xbox FATX partition reader."""

    def __init__(self, disk: DiskImage, drive: str = "E") -> None:
        key = drive.upper().rstrip(":\\/")
        if key not in XBOX_PARTITIONS:
            raise ValueError(f"Unknown Xbox partition '{drive}' (expected C, E, X, Y, or Z)")

        part_offset, fixed_size = XBOX_PARTITIONS[key]
        if part_offset >= disk.size:
            raise ValueError(f"Disk image ({disk.size} bytes) is smaller than partition {key}: offset {part_offset:#x}")

        avail = disk.size - part_offset
        hdr = disk.read_at(part_offset, FATX_HEADER_SIZE)
        magic, _serial, spc, root_cluster = struct.unpack_from("<4sIII", hdr, 0)
        if magic != b"FATX":
            raise ValueError(f"No FATX signature found on {key}: at {part_offset:#x} (got {magic!r})")
        if spc == 0 or (spc & (spc - 1)) != 0:
            raise ValueError(f"Invalid FATX sectors_per_cluster={spc}")

        self._disk = disk
        self.drive = key
        self.part_offset = part_offset
        self.bytes_per_cluster = spc * FATX_SECTOR_SIZE
        self.root_cluster = root_cluster
        self._fat_offset = part_offset + FATX_HEADER_SIZE

        candidates: list[int] = [fixed_size] if fixed_size is not None else [min(avail, RETAIL_E_MAX_SIZE), avail]
        chosen = candidates[0]
        for cand in candidates:
            if self._configure_geometry(cand) and self._looks_like_root_dir():
                chosen = cand
                break
        self._configure_geometry(chosen)

    def _configure_geometry(self, part_size: int) -> bool:
        self.part_size = part_size
        self.cluster_count = part_size // self.bytes_per_cluster
        self.is_fat32 = (self.cluster_count + 1) >= 0xFFF0
        self._fat_entry_size = 4 if self.is_fat32 else 2
        self._eoc_min = 0xFFFFFFF0 if self.is_fat32 else 0xFFF0
        raw_fat = (self.cluster_count + 1) * self._fat_entry_size
        self._fat_bytes = ((raw_fat + 0xFFF) // 0x1000) * 0x1000
        self._data_offset = self._fat_offset + self._fat_bytes
        self._fat_cache = self._disk.read_at(self._fat_offset, self._fat_bytes)
        return self._data_offset < self.part_offset + self.part_size

    def _looks_like_root_dir(self) -> bool:
        if self.root_cluster < 1 or self.root_cluster > self.cluster_count:
            return False
        raw = self._read_cluster_bytes(self.root_cluster)
        # Check first dirent: either empty (0x00/0xFF), deleted (0xE5), or valid filename length 1..42
        name_len = raw[0]
        if name_len in (0x00, 0xFF, 0xE5):
            return True
        if 1 <= name_len <= 42:
            name_bytes = raw[2 : 2 + name_len]
            return all(32 <= b <= 126 for b in name_bytes)
        return False

    def _next_cluster(self, cluster: int) -> int | None:
        off = cluster * self._fat_entry_size
        if off + self._fat_entry_size > len(self._fat_cache):
            return None
        val = (
            struct.unpack_from("<I", self._fat_cache, off)[0]
            if self.is_fat32
            else struct.unpack_from("<H", self._fat_cache, off)[0]
        )
        if val == 0 or val >= self._eoc_min or val > self.cluster_count:
            return None
        return val

    def _cluster_chain(self, first_cluster: int) -> list[int]:
        chain: list[int] = []
        seen: set[int] = set()
        cur: int | None = first_cluster
        while cur is not None and cur >= 1 and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = self._next_cluster(cur)
        return chain

    def _read_cluster_bytes(self, cluster: int) -> bytes:
        off = self._data_offset + (cluster - 1) * self.bytes_per_cluster
        return self._disk.read_at(off, self.bytes_per_cluster)

    def list_dir(self, cluster: int | None = None) -> list[FatxEntry]:
        start = self.root_cluster if cluster is None else cluster
        entries: list[FatxEntry] = []
        for c in self._cluster_chain(start):
            buf = self._read_cluster_bytes(c)
            for off in range(0, len(buf), FATX_DIRENT_SIZE):
                name_len = buf[off]
                if name_len in (0x00, 0xFF):
                    return entries
                if name_len == 0xE5 or name_len > 42:
                    continue
                attr = buf[off + 1]
                name = buf[off + 2 : off + 2 + name_len].decode("latin-1", errors="replace")
                first_cluster, file_size = struct.unpack_from("<II", buf, off + 0x2C)
                entries.append(
                    FatxEntry(
                        name=name,
                        is_dir=bool(attr & FATX_ATTR_DIRECTORY),
                        first_cluster=first_cluster,
                        size=file_size,
                    )
                )
        return entries

    def resolve(self, rel_path: str) -> FatxEntry | None:
        parts = [p for p in rel_path.replace("\\", "/").strip("/").split("/") if p]
        if not parts:
            return FatxEntry(name="", is_dir=True, first_cluster=self.root_cluster, size=0)
        cur_cluster = self.root_cluster
        entry: FatxEntry | None = None
        for idx, part in enumerate(parts):
            match = next((e for e in self.list_dir(cur_cluster) if e.name.lower() == part.lower()), None)
            if match is None:
                return None
            entry = match
            if idx < len(parts) - 1:
                if not match.is_dir:
                    return None
                cur_cluster = match.first_cluster
        return entry

    def read_file(self, entry: FatxEntry) -> bytes:
        if entry.is_dir:
            raise IsADirectoryError(entry.name)
        if entry.size == 0 or entry.first_cluster == 0:
            return b""
        out = bytearray()
        remaining = entry.size
        for c in self._cluster_chain(entry.first_cluster):
            if remaining <= 0:
                break
            chunk = self._read_cluster_bytes(c)
            take = min(remaining, len(chunk))
            out.extend(chunk[:take])
            remaining -= take
        return bytes(out)

    def extract_tree(self, rel_path: str, dest_dir: str | os.PathLike[str]) -> list[Path]:
        entry = self.resolve(rel_path)
        if entry is None:
            raise FileNotFoundError(f"{self.drive}:\\{rel_path} not found in FATX image")
        dest = Path(dest_dir)
        extracted: list[Path] = []

        def _walk(ent: FatxEntry, target: Path) -> None:
            if ent.is_dir:
                target.mkdir(parents=True, exist_ok=True)
                for child in self.list_dir(ent.first_cluster):
                    _walk(child, target / child.name)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(self.read_file(ent))
                extracted.append(target)

        _walk(entry, dest if entry.is_dir else dest / entry.name)
        return extracted