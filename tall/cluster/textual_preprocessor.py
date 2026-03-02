class TextualPreprocessor(object):
    """Applies fixed-length truncation used by CTRL training/evaluation."""

    def __init__(self, sent_vec_dim=4800, semantic_size=4800):
        self.sent_vec_dim = sent_vec_dim
        self.semantic_size = semantic_size

    def training_vector(self, sent_vec):
        return sent_vec[:self.sent_vec_dim]

    def inference_vector(self, sent_vec):
        return sent_vec[:self.semantic_size]

