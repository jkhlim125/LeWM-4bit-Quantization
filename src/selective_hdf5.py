"""Read recovered Reacher rows; fail closed on absent pixel chunks."""
import json
from pathlib import Path
import numpy as np
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset

class SelectiveHDF5Dataset(HDF5Dataset):
    def __init__(self, manifest_path, **kwargs):
        self.manifest=json.loads(Path(manifest_path).read_text())
        if self.manifest.get('status')!='complete':raise ValueError('recovery incomplete')
        self.allowed_chunks=set(self.manifest['pixel_chunk_starts'])
        if 'pixels' in kwargs.get('keys_to_cache',[]):raise ValueError('cannot cache partial pixels')
        super().__init__(path=self.manifest['path'],**kwargs)
    def _check_rows(self, rows):
        for row in np.asarray(rows).reshape(-1):
            if int(row)//100*100 not in self.allowed_chunks:
                raise IndexError(f'Reacher pixel row {row} was not recovered')
    def get_row_data(self,row_idx):
        self._check_rows(row_idx)
        return super().get_row_data(row_idx)
    def _get_col(self,col):
        if col=='pixels':raise ValueError('full pixel column is unavailable')
        return super()._get_col(col)
    def _load_slice(self,ep_idx,start,end):
        self._check_rows(range(int(self.offsets[ep_idx])+start,int(self.offsets[ep_idx])+end))
        return super()._load_slice(ep_idx,start,end)
