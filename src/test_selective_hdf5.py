"""Ensure missing pixel chunks cannot silently become zero-valued samples."""
import json, tempfile, unittest
from pathlib import Path
import h5py
import numpy as np
from selective_hdf5 import SelectiveHDF5Dataset

class SelectiveTests(unittest.TestCase):
    def test_fail_closed_and_preserve_complete_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); path=root/'partial.h5'
            with h5py.File(path,'w') as f:
                f['ep_len']=np.array([300]);f['ep_offset']=np.array([0])
                f['action']=np.arange(600).reshape(300,2)
                f.create_dataset('pixels',data=np.ones((300,2,2,3),dtype=np.uint8),chunks=(100,2,2,3))
            manifest=root/'manifest.json'
            manifest.write_text(json.dumps(dict(status='complete',path=str(path),pixel_chunk_starts=[100])))
            d=SelectiveHDF5Dataset(manifest,keys_to_cache=['action'])
            self.assertEqual(d.get_row_data(150)['pixels'].sum(),12)
            self.assertEqual(d.get_col_data('action').shape,(300,2))
            with self.assertRaises(IndexError):d.get_row_data(99)
            with self.assertRaises(IndexError):d.get_row_data([100,200])
            with self.assertRaises(ValueError):d.get_col_data('pixels')
            with self.assertRaises(IndexError):d._load_slice(0,199,201)
            if d.h5_file is not None:d.h5_file.close()

if __name__=='__main__':unittest.main()
