#!/usr/bin/env python
# coding: utf-8

# IMPORTING THE LIBRARIES

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# IMPORTING THE DATASET

# In[2]:


dataset=pd.read_csv("Restaurant_Reviews.tsv",delimiter='\t',quoting=3)


# In[3]:


print(dataset.head())
print(dataset.tail())


# CLEANING THE TEXTS

# In[4]:


import nltk
import re
nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
list1=[]
stopword=stopwords.words('english')
stopword.remove('not')
for i in range(0,1000):
  review=re.sub('[^a-zA-Z]',' ',dataset['Review'][i])
  review=review.lower()
  review=review.split()
  ps=PorterStemmer()
  review = [ps.stem(word) for word in review if word not in stopword]
  review=' '.join(review)
  list1.append(review)
print(list1)


# Creating The Bag Of Words Model

# In[5]:


from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer()
x=cv.fit_transform(list1).toarray()
y=dataset.iloc[:,-1].values


# In[6]:


print(len(x[0]))


# Splitting The Dataset Into Training Set And Test Set

# In[7]:


from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,random_state=0)


# Training The Model

# In[8]:


from sklearn.naive_bayes import GaussianNB
classifier=GaussianNB()
classifier.fit(x_train,y_train)


# Predicting The Test Set Results

# In[9]:


y_pred=classifier.predict(x_test)
print(np.concatenate((y_pred.reshape(len(y_pred),1),y_test.reshape(len(y_test),1)),1))


# Confusion Matrix & Accuracy Score

# In[10]:


from sklearn.metrics import confusion_matrix,accuracy_score
cm=confusion_matrix(y_test,y_pred)
print(accuracy_score(y_test,y_pred))
print(cm)


# Predicting A Single Review

# Positive Review

# In[11]:


new_review = 'i loved this restaurent so much and food also very tasty :)'
review=re.sub('[^a-zA-Z]',' ',new_review)
review=review.lower()
review=review.split()
ps=PorterStemmer()
review = [ps.stem(word) for word in review if word not in stopword]
review=' '.join(review)
new_list=[review]
print(new_list)
k=cv.transform(new_list).toarray()
new_Ypred=classifier.predict(k)
print(new_Ypred)


# Negative Review

# In[12]:


new_review = 'i hate this restaurent so much and food also worst :)'
review=re.sub('[^a-zA-Z]',' ',new_review)
review=review.lower()
review=review.split()
ps=PorterStemmer()
review = [ps.stem(word) for word in review if word not in stopword]
review=' '.join(review)
new_list=[review]
print(new_list)
k=cv.transform(new_list).toarray()
new_Ypred=classifier.predict(k)
print(new_Ypred)

