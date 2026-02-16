####  import thu vien can thiet
import string
import nltk
nltk.download ('stopwords')
nltk.download ('punkt')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

##### doc file

DATA_PATH = '2cls_spam_text_cls.csv'
df = pd.read_csv(DATA_PATH)

messages = df['Message'].value.tolist()
labels = df['Category'].values.tolist()

#### tien xu li du lieu

######   ham viet chu thuong
def lowercase(text):
  return text.lower ()

######  ham xoa cac ki tu dac biet
def punctuation_removal(text):
  translator = str.maketrans('', '' , string.punctuation)
  return text.translate (translator)

##### ham chuyen thanh cac tu rieng
def tokenize(text):
  return nltk.word_tokenize(text)

###### ham xoa cac mao tu
def remove_stopwords(tokens):
  stopwords = nltk.corpus.stopwords.words('english')

  return [token for token in tokens if token not in stopwords]

#######   ham rut gon tu
def stemming(tokens):
  stemmer = nltk.PorterStemmer()
  return [stemmer.stem(token) for token in tokens]

def preprocess_text(text):
  text = lowercase(text)
  text = punctuation_removal(text)
  tokens = tokenize(text)
  tokens = remove_stopwords(tokens)
  tokens = stemming(tokens)

  return tokens
messages = [preprocess_text(message) for message in messages]

####  ham tao dict de chua ca tu sau tien xu li du lieu
def create_dictionary(messages):
  dictionary = []

  for tokens in messages:
    for token in tokens:
      if token not in dictionary:
        dictionary.append(token)

  return dictionary
dictionary = create_dictionary(messages)

#####   ham chua tan suat xuat hien cua tu

def create_features(tokes, dictionary):
  features = np.zeros(len(dictionary))

  for token in tokes:
    if token in dictionary:
      features[dictionary.index(token)] += 1

  return features
X = np.array([create_features(tokens,dictionary) for tokens in messages])

##### tien xu li du lieu nhan

# >> Classes : [’ham ’ ’spam ’]
# >> Encoded labels : [0 0 1 ... 0 0 0]

le = LabelEncoder()
y = le. fit_transform(labels)
print (f'Classes : {le. classes_ }')
print (f'Encoded labels : {y}')

######   chia du lieu ra thanh ba bo VAL/TEST/TRAIN

VAL_SIZE = 0.2
TEST_SIZE = 0.125
SEED = 0

X_train, X_val, y_train, y_val = train_test_split(X, y,
                                                  test_size=VAL_SIZE,
                                                  shuffle=True,
                                                  random_state=SEED)
X_train, X_test, y_train, y_test = train_test_split(X_train, y_train,
                                                    test_size=TEST_SIZE,
                                                    shuffle=True,
                                                    random_state=SEED)


#### huan luyen mo hinh

model = GaussianNB()
print('Start training...')
model = model.fit(X_train, y_train)
print('Training completed!')

######    danh gia mo hinh

y_val_pred = model.predict(X_val)
y_test_pred = model.predict(X_test)
val_accuracy = accuracy_score(y_val, y_val_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
print(f'Val accuracy: {val_accuracy}')
print(f'Test accuracy: {test_accuracy}')


########   ham du doan

def predict(text, model, dictionary):
    processed_text = preprocess_text(text)
    features = create_features(text, dictionary)
    features = np.array(features).reshape(1, -1)
    prediction = model.predict(features)
    prediction_cls = le.inverse_transform(prediction)[0]

    return prediction_cls

test_input = 'I am actually thinking a way of doing something useful'
prediction_cls = predict(test_input, model, dictionary)
print(f'Prediction: {prediction_cls}')


