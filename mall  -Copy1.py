#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os 


# In[3]:


df=pd.read_csv("Mall_Customers.csv")


# In[4]:


df


# In[5]:


df.info()


# In[6]:


df.describe()


# In[7]:


df.shape


# In[8]:


df.head()


# In[9]:


df.tail()


# In[10]:


df.nunique()


# In[11]:


df.isnull


# In[12]:


df


# In[13]:


df.rename(columns={'Annual Income (k$)':'Annual_Income','Spending Score (1-100)':'Spending_Score'},inplace=True)


# In[14]:


df


# In[15]:


plt.figure(figsize=(20,5))   # it can describe width and height 
sns.countplot(df['Age'])
plt.title('Age Distribution')
plt.xlabel('Age')
plt.show()


# In[16]:


plt.figure(figsize=(15,5))   # it can describe width and height 
sns.countplot(df['Spending_Score'])
plt.title('Spending')
plt.xlabel('score')
plt.show()


# In[17]:


plt.figure(figsize=(15,5))
plt.subplot(1,2,1)     # is use  to create figure , grid ,position  
sns.distplot(df['Age'], color="red")
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')

plt.subplot(1,2,2)
sns.distplot(df['Annual_Income'],color='green')
plt.title('Annual Income Distribution')
plt.xlabel('Annual Income')
plt.ylabel('Count')


# In[18]:


x = df.loc[:,['Age' , 'Annual_Income']].values


# In[19]:


from sklearn.cluster import KMeans
inertias = []
for i in range(1,11):
    kmeans = KMeans(n_clusters=i)
    kmeans.fit(x)
    inertias.append(kmeans.inertia_)

plt.plot(range(1,11), inertias, marker='o')
plt.title('Elbow method')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.show()


# In[20]:


kmeans = KMeans(n_clusters=4,init='k-means++',max_iter=300,n_init=10,random_state=0,algorithm='elkan')
y_means = kmeans.fit_predict(x) 


# In[21]:


plt.figure(figsize=(15,10))
plt.scatter(x[y_means==0,0],x[y_means==0,1],s=100,c='red',label='cluster1')
plt.scatter(x[y_means==1,0],x[y_means==1,1],s=100,c='yellow',label='cluster2')
plt.scatter(x[y_means==2,0],x[y_means==2,1],s=100,c='green',label='cluster3')
plt.scatter(x[y_means==3,0],x[y_means==3,1],s=100,c='blue',label='cluster4')

plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],s=300,c='black',label='centroids')
plt.title('Age wise Annual Income Cluster')
plt.xlabel('Age')
plt.ylabel('Annual Income($)')
plt.legend()
plt.show()


# In[ ]:





# In[ ]:




