import tensorflow.compat.v1 as tf

from util.cnn import fc_layer as fc

tf.disable_v2_behavior()


class VisualFeatureExtractor(object):
    """Visual feature projection to shared semantic space."""

    def __init__(self, semantic_size):
        self.semantic_size = semantic_size

    def extract(self, visual_feature, scope_name):
        transformed = fc(scope_name, visual_feature, output_dim=self.semantic_size)
        return tf.nn.l2_normalize(transformed, axis=1)

