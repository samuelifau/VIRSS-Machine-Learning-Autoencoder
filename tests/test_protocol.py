from pathlib import Path
import tempfile
import unittest
import json
import numpy as np
import pandas as pd
import torch

from viirs_ae import observed, hidden, evaluate
from viirs_ae.multisource import MultiSourceAE
from viirs_ae.spatial import SpatialAutoencoder

ROOT = Path(__file__).resolve().parents[1]


class Protocol(unittest.TestCase):
    def test_architecture(self):
        net = observed.WindowAutoencoder(96, 64, 16, 32)
        layers = [m for m in net.modules() if isinstance(m, torch.nn.Linear)]
        self.assertEqual([(m.in_features,m.out_features) for m in layers], [(96,64),(64,16),(16,64),(64,32)])
        x, z = net(torch.zeros(2,96))
        self.assertEqual((x.shape,z.shape), ((2,32),(2,16)))
        spatial = SpatialAutoencoder(598,128,16)
        self.assertEqual(spatial.encoder[0].in_features, 1196)

    def test_configuration_and_mask_aware_inputs(self):
        b0 = json.loads((ROOT/"configs/feature_sets.json").read_text())["B0"]
        cfg = json.loads((ROOT/"configs/temporal.json").read_text())
        self.assertEqual((cfg["latent_dim"], cfg["window_stride_eligible_dates"]), (observed.LATENT_DIM, observed.WINDOW_STRIDE))
        self.assertEqual(len(b0), 14)
        for width in (2,4,8):
            model = MultiSourceAE(len(b0),width,"A3")
            missing = torch.zeros(2,14)
            out, z = model(torch.full_like(missing,float("nan")),missing)
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual((out.shape,z.shape), ((2,14),(2,width)))

    def test_window_order_end_and_corruption(self):
        dates = pd.date_range("2023-01-01",periods=42,freq="2D")
        v = np.arange(42,dtype=np.float32)[None,:]
        m = np.ones_like(v); m[:,0] = 0
        x,y,mask,meta,_ = observed.build_windows(v,m,dates,["example"],32,8)
        self.assertEqual(meta.start_column_index.tolist(), [0,8,10])
        np.testing.assert_array_equal(x[:,::3],y)
        xc,h = evaluate.fixed_corruption(x,y,mask,.15,2027,32)
        xc2,h2 = hidden.fixed_corruption(x,y,mask,.15,2027,32)
        np.testing.assert_array_equal(xc,xc2)
        np.testing.assert_array_equal(h,h2)
        self.assertTrue(np.all(h<=mask))
        self.assertTrue((xc[:,::3][h.astype(bool)]==0).all())
        np.testing.assert_array_equal(xc[:,2::3],x[:,2::3])

    def test_split_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"matrix.csv"
            p.write_text("pixel_id,2024-01-01\np,1\n")
            with self.assertRaisesRegex(ValueError, "frozen split"):
                observed.load_pair(p,p,"train")

    def test_masked_loss(self):
        y = torch.tensor([[1.,100.]])
        loss, n = observed.masked_loss_sum(torch.zeros_like(y),y,torch.tensor([[1.,0.]]))
        self.assertEqual((loss.item(),n.item()), (1.,1.))

    def test_published_evidence(self):
        frame = pd.read_csv(ROOT/"evidence/matched_reconstruction.csv")
        self.assertFalse(frame.duplicated(["split","method"]).any())
        self.assertEqual(set(frame.method), {"PCA16","observed_ae","hidden_ae"})
        self.assertEqual(frame.groupby("split").hidden_cells.unique().map(list).to_dict(),
                         {"test":[47097],"validation":[53189]})
        history = pd.read_csv(ROOT/"evidence/history.csv")
        self.assertEqual(history.loc[history.groupby("method").validation.idxmin()].set_index("method").epoch.to_dict(),
                         {"hidden_ae":4,"observed_ae":297})

if __name__ == "__main__":
    unittest.main()
