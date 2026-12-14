import sys
from pathlib import Path
import pandas as pd
from PIL import Image

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import D1_data_validation as d1
import D2_label_generation as d2
import D3_dataset_preparation as d3


if __name__ == '__main__':
    f,p = d1.run()
    d,stats = d2.run(p)
    output = d3.run(f,p,d,stats)
    for path in ROOT.rglob('*'):
        if path.suffix == '.csv':
            if pd.read_csv(path).empty:
                raise ValueError(path)
        elif path.suffix == '.png':
            with Image.open(path) as im:
                if any(abs(v-300)>.1 for v in im.info['dpi']):
                    raise ValueError(path)
                im.verify()
        elif path.suffix in ['.py','.md','.txt']:
            if not path.read_text(encoding='utf-8-sig').strip():
                raise ValueError(path)
    print('D1-D3 complete. Provisional output:', output)
