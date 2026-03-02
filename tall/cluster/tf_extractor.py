import tensorflow.compat.v1 as tf

from util.cnn import fc_layer as fc

tf.disable_v2_behavior()


class TextFeatureExtractor(object):
    """Sentence feature projection to shared semantic space."""

    def __init__(self, semantic_size):
        self.semantic_size = semantic_size

    def extract(self, sentence_embed, scope_name):
        transformed = fc(scope_name, sentence_embed, output_dim=self.semantic_size)
        return tf.nn.l2_normalize(transformed, axis=1)

