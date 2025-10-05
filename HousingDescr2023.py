
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import sklearn as sk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import seaborn as sns
import openpyxl as xl


hous_a = pd.read_excel('HousesDat2023a.xlsx')
print(hous_a.head())
print(hous_a.describe())
print(hous_a.isnull().sum())
print(hous_a.info())


nltk.download('stopwords')
stop_words = set(stopwords.words('english'))


#Preprocessing
def preprocessing_reviews_stopwords(hous_a):
    hous_a['Desc3'] = hous_a['Desc3'].str.lower()
    hous_a['Desc3'] = hous_a['Desc3'].apply(lambda x: ' '.join([word for word in x.split() if word not in stop_words]))
    return hous_a

hous_cleaned = preprocessing_reviews_stopwords(hous_a)

print('this is house cleaned:\n', hous_cleaned['Desc3'].head(15))


#Price Distribution
More1M_counts = hous_cleaned['More1M'].value_counts()
plt.figure(figsize = (6,4))
More1M_counts.plot(kind = 'bar', color = ['blue', 'green'])
plt.title('More1M Distribution')
plt.xlabel('More1M')
plt.ylabel('Count')
plt.xticks(ticks=[0, 1], labels=['Less than 1 Mil', 'More tha 1 Mil'], rotation=0)
plt.show()

#Word Cloud for Price Distribution
more_price = hous_cleaned[hous_cleaned['More1M'] == 1]['Desc3']
print('This is more_price:\n', more_price.head())

more_text = ' '.join(more_price)
wordcloud = WordCloud(width=800, height=400).generate(more_text)
plt.figure(figsize = (8,6))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title('More than $1M')
plt.show()

less_price = hous_cleaned[hous_cleaned['More1M'] == 0]['Desc3']
less_text = ' '.join(less_price)
wordcloud = WordCloud(width=800, height=400).generate(less_text)
plt.figure(figsize = (8,6))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title('Less than $1M')
plt.show()

vectorizer = TfidfVectorizer(max_features=500)
X = vectorizer.fit_transform(hous_cleaned['Desc3'])
y = hous_cleaned['More1M']

#print('This is X:\n', X)
#print('This is y:\n', y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_prad = model.predict(X_test)
accuracy = accuracy_score(y_test, y_prad)
confusion_matrix = confusion_matrix(y_test, y_prad)

sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap="Reds")
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()
print('Accuracy:', accuracy)





