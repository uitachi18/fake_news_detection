from transformers import BertModel, BertConfig
import torch.nn as nn

class FakeNewsClassifier(nn.Module):
    def __init__(self, pretrained_model_name="bert-base-uncased", num_labels=2):
        super(FakeNewsClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(pretrained_model_name)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs[1]
        return self.classifier(pooled_output)