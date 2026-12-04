# GloVe + LSTM Results

## Test Set Metrics

| Metric | Value |
| --- | --- |
| Accuracy | 0.8692 |
| Precision | 0.8696 |
| Recall | 0.8686 |
| F1 Score | 0.8691 |
| Training Time (s) | 166.84 |
| Trainable Parameters | 3,131,298 |

## Confusion Matrix

| Actual \ Predicted | Negative (0) | Positive (1) |
| --- | --- | --- |
| Negative (0) | 10872 | 1628 |
| Positive (1) | 1642 | 10858 |

![Confusion Matrix](lstm_confusion_matrix.png)

![Training Curves](lstm_training_curves.png)

## Hyperparameters

```json
{
  "embedding_dim": 100,
  "hidden_dim": 128,
  "num_layers": 2,
  "bidirectional": true,
  "dropout": 0.5,
  "num_classes": 2,
  "freeze_embeddings": false,
  "pad_idx": 0,
  "glove_dim": 100,
  "batch_size": 64,
  "learning_rate": 0.001,
  "epochs": 10,
  "max_length": 256,
  "seed": 42
}
```

## Top Confident Misclassifications

1. **True: Negative | Pred: Positive (conf: 0.9997)**: "This is definitely one of the best Kung fu movies in the history of Cinema. The screenplay is really well done (which is not often the case for this type of movies) and you can see that Chuck (in one of his first role)is a great actor. The ..."
2. **True: Negative | Pred: Positive (conf: 0.9997)**: "Masterpiece. Carrot Top blows the screen away. Never has one movie captured the essence of the human spirit quite like "Chairman of the Board." 10/10... don't miss this instant classic...."
3. **True: Negative | Pred: Positive (conf: 0.9997)**: "This movie was pure genius. John Waters is brilliant. It is hilarious and I am not sick of it even after seeing it about 20 times since I bought it a few months ago. The acting is great, although Ricki Lake could have been better. And Johnn..."
4. **True: Negative | Pred: Positive (conf: 0.9995)**: "Just watched on UbuWeb this early experimental short film directed by William Vance and Orson Welles. Yes, you read that right, Orson Welles! Years before he gained fame for radio's "The War of the Worlds" and his feature debut Citizen Kane..."
5. **True: Negative | Pred: Positive (conf: 0.9995)**: "This was a very nice concert by the one and only MJ. The choreography was excellent and the costumes were decent. The vocals were okay. i have to admit that his vocals were crap on Human Nature and Billie Jean. You couldn't hear him half th..."
6. **True: Positive | Pred: Negative (conf: 0.9994)**: "Toy Soldiers is an okay action movie but what really stands out is the amount of effort that the scriptwriters and director put into portraying American counter-terrorist forces accurately. Just check out the end credits--there are more tha..."
7. **True: Negative | Pred: Positive (conf: 0.9993)**: "Ruggero Deodato is often credited for inventing the cannibal subgenre with JUNGLE HOLOCAUST in 1975. But director Umberto Lenzi, usually acknowledged as a Deodato rip-off, directed THE MAN FROM DEEP RIVER 3 years earlier in 1972. Is it a wo..."
8. **True: Negative | Pred: Positive (conf: 0.9993)**: "<br /><br />I was fascinated to read the range of opinions on `Circus' from `awesome, breathtaking, brilliant' and most things between right down to `Golden Turkey candidate'. I find myself in the latter camp.<br /><br />The producers obvio..."
9. **True: Negative | Pred: Positive (conf: 0.9993)**: "The Brave One is about a New York radio show host named Erica Bain (Jodie Foster). Her life is a dream living in the city she grew up in and loves. She has her great fiancé David (Naveen Andrews), whom she is planning to marry. But one nigh..."
10. **True: Negative | Pred: Positive (conf: 0.9993)**: "Well, This was my first IMAX experience so I was pretty blown away about that, primarily; although with hindsight, I can't help wishing that it had been some other (less monochrome)film.<br /><br />Magnificent Desolation very much had the "..."
