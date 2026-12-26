import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import prepare_image, predict_color, load_model

class ModelFixture:
    def predict(self, batch, verbose=0):
        assert batch.shape == (1,150,150,3)
        result = np.zeros((1,12), dtype=np.float32)
        result[0,3] = .75
        result[0,0] = .25
        return result

class InferenceTests(unittest.TestCase):
    def test_rgb_preprocessing(self):
        sample=Image.new("RGB",(12,9),(255,0,0))
        batch=prepare_image(sample)
        self.assertEqual(batch.shape,(1,150,150,3))
        np.testing.assert_allclose(batch[0,0,0],[1,-1,-1],atol=1e-6)
    def test_rgba_and_prediction(self):
        sample=Image.new("RGBA",(8,8),(0,255,0,255))
        label,confidence=predict_color(ModelFixture(),sample)
        self.assertEqual(label,"green")
        self.assertAlmostEqual(confidence,75.0,places=5)
    def test_missing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_model(Path(tmp)/"absent.h5")
    @unittest.skipUnless(os.getenv("COLOR_TEST_MODEL_PATH") and importlib.util.find_spec("tensorflow"),"Requires the authorized local model and TensorFlow runtime")
    def test_real_model(self):
        self.assertTrue(Path(os.environ["COLOR_TEST_MODEL_PATH"]).is_file())
        model=load_model(Path(os.environ["COLOR_TEST_MODEL_PATH"]))
        label,confidence=predict_color(model,Image.new("RGB",(150,150),(75,120,220)))
        self.assertIn(label,("black","blue","brown","green","grey","orange","pink","purple","red","silver","white","yellow"))
        self.assertTrue(0<=confidence<=100)

if __name__=="__main__":unittest.main()
