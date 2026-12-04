# BERT (bert-base-uncased) Results

## Test Set Metrics

| Metric | Value |
| --- | --- |
| Accuracy | 0.9225 |
| Precision | 0.9173 |
| Recall | 0.9287 |
| F1 Score | 0.9230 |
| Training Time (s) | 2875.88 |
| Trainable Parameters | 109,483,778 |

## Confusion Matrix

| Actual \ Predicted | Negative (0) | Positive (1) |
| --- | --- | --- |
| Negative (0) | 11454 | 1046 |
| Positive (1) | 891 | 11609 |

![Confusion Matrix](bert_confusion_matrix.png)

![Training Curves](bert_training_curves.png)

## Hyperparameters

```json
{
  "model_name": "bert-base-uncased",
  "num_classes": 2,
  "max_length": 256,
  "batch_size": 16,
  "learning_rate": 2e-05,
  "weight_decay": 0.01,
  "warmup_ratio": 0.1,
  "epochs": 3,
  "seed": 42
}
```

## Top Confident Misclassifications

1. **True: Positive | Pred: Negative (conf: 0.9984)**: "Obviously made on the cheap to capitalize on the notorious "Mandingo," this crassly pandering hunk of blithely rancid Italian sexploitation junk really pours on the sordid stuff with a commendable lack of taste and restraint: The evil arrog..."
2. **True: Positive | Pred: Negative (conf: 0.9983)**: "First of all , you should watch this only if you don't mind the lack of subtitles , pornography , kinky sex and utter , horrifying and truly shocking depravity . I mentioned kinky sex , but to call sex in the second half of the movie " kink..."
3. **True: Positive | Pred: Negative (conf: 0.9981)**: "This was one of the worst Columbo episodes that I have seen, However, I am only in the second season.<br /><br />The typical Columbo activities are both amusing and irritating. His cigar ashes causing him trouble have been seen before, And ..."
4. **True: Positive | Pred: Negative (conf: 0.9981)**: "Actually I'll admit I'm a political junkie, so this resonated with me, but the erratic nature of Ms. Green (yes I know what they did to her), but the ending was such a copout and totally inconsistent with the film itself.<br /><br />Why can..."
5. **True: Positive | Pred: Negative (conf: 0.9981)**: "This is the kind of movie that you rent when you are incredibly tired, or impaired in some other way... The acting in this movie is so bad it seems intentional, and to let you know how bad the special effects are, there is one scene when th..."
6. **True: Positive | Pred: Negative (conf: 0.9980)**: "OK. Who ever invented this film hates humanity and wants to see them all slit their throats. This "film" was absolute and utter filth. What the heck was up with the weird old bags eyes? Seriously, was she on some sort of horrible drug and t..."
7. **True: Positive | Pred: Negative (conf: 0.9979)**: "This cheapo remake of the terrific Five Star Final suffers from terrible acting. Humphrey Bogart stars as the manager of a sleazoid radio station that is desperate to boost sagging ratings. The owner decides to have a series of morality pla..."
8. **True: Positive | Pred: Negative (conf: 0.9979)**: "I just saw this movie in a sneak preview and before reading my comment you have to know that it is very subjective because I love Techno, Trance, Club, House and music like that.<br /><br />The movie deals with Carl, whose brother Jason (or..."
9. **True: Positive | Pred: Negative (conf: 0.9979)**: "Every time the supposed explorers and we , the audience, is primed to set its first sights one of the wonderous new worlds, for some ungodly reason, the filmmakers decided to distract with an "emergency" or some false alarm or some bit of a..."
10. **True: Positive | Pred: Negative (conf: 0.9978)**: "I swore I would never allow myself to devolve into to the bogus authority figures of the sixties who told me things were better in the "good old days"  the current Australian Prime Minister is a sordid example of just such a mind set.<br /..."
