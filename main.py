#import require python classes and packages
import os
import cv2
import numpy as np
#from keras.utils.np_utils import to_categorical
from keras.utils import to_categorical
from keras.layers import MaxPooling2D
from keras.layers import Dense, Flatten
from keras.layers import Convolution2D
from keras.models import Sequential
import pickle
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from keras.callbacks import ModelCheckpoint
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import svm
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

#global variables
X = []
Y = []
path = "Dataset"
labels = []

#load class labels
for root, dirs, directory in os.walk(path):
    for j in range(len(directory)):
        name = os.path.basename(root)
        if name not in labels:
            labels.append(name.strip())

def getLabel(name):
    index = -1
    for i in range(len(labels)):
        if labels[i] == name:
            index = i
            break
    return index

print("Accident Class Labels found in dataset :", labels)

#load dataset
if os.path.exists('model/X.txt.npy'):
    X = np.load('model/X.txt.npy')
    Y = np.load('model/Y.txt.npy')
else:
    for root, dirs, directory in os.walk(path):
        for j in range(len(directory)):
            name = os.path.basename(root)

            if 'Thumbs.db' not in directory[j]:
                img = cv2.imread(root+"/"+directory[j])
                img = cv2.resize(img,(64,64))
                X.append(img)

                label = getLabel(name)
                Y.append(label)

    X = np.asarray(X)
    Y = np.asarray(Y)

    np.save('model/X.txt',X)
    np.save('model/Y.txt',Y)

print("Dataset Loading Completed")
print("Total images found in dataset :",X.shape[0])

#visualize dataset
names, count = np.unique(Y, return_counts=True)
plt.bar(labels,count)
plt.title("Dataset Class Distribution")
plt.show()

#preprocess
X = X.astype('float32')
X = X/255

indices = np.arange(X.shape[0])
np.random.shuffle(indices)

X = X[indices]
Y = Y[indices]

Y = to_categorical(Y)

X_train,X_test,y_train,y_test = train_test_split(X,Y,test_size=0.2)

print("Dataset Image Processing Completed")
print("Training images :",X_train.shape[0])
print("Testing images :",X_test.shape[0])

accuracy=[]
precision=[]
recall=[]
fscore=[]

def calculateMetrics(algorithm,predict,y_test):

    a = accuracy_score(y_test,predict)*100
    p = precision_score(y_test,predict,average='macro')*100
    r = recall_score(y_test,predict,average='macro')*100
    f = f1_score(y_test,predict,average='macro')*100

    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    print(algorithm,"Accuracy :",a)
    print(algorithm,"Precision :",p)
    print(algorithm,"Recall :",r)
    print(algorithm,"FScore :",f)

    conf_matrix = confusion_matrix(y_test,predict)

    plt.figure(figsize=(5,3))
    sns.heatmap(conf_matrix,annot=True,xticklabels=labels,yticklabels=labels)
    plt.title(algorithm+" Confusion Matrix")
    plt.show()


#CNN MODEL
cnn_model = Sequential()

cnn_model.add(Convolution2D(32,(3,3),input_shape=(64,64,3),activation='relu'))
cnn_model.add(MaxPooling2D(pool_size=(2,2)))

cnn_model.add(Convolution2D(32,(3,3),activation='relu'))
cnn_model.add(MaxPooling2D(pool_size=(2,2)))

cnn_model.add(Flatten())

cnn_model.add(Dense(256,activation='relu'))
cnn_model.add(Dense(y_train.shape[1],activation='softmax'))

cnn_model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])

if os.path.exists("model/cnn_weights.hdf5")==False:

    checkpoint=ModelCheckpoint(filepath='model/cnn_weights.hdf5',
                               verbose=1,
                               save_best_only=True)

    hist=cnn_model.fit(X_train,y_train,
                       batch_size=32,
                       epochs=15,
                       validation_data=(X_test,y_test),
                       callbacks=[checkpoint],
                       verbose=1)

    f=open('model/cnn_history.pckl','wb')
    pickle.dump(hist.history,f)
    f.close()

else:
    cnn_model.load_weights("model/cnn_weights.hdf5")


#CNN prediction
predict=cnn_model.predict(X_test)
predict=np.argmax(predict,axis=1)

y_test1=np.argmax(y_test,axis=1)

calculateMetrics("CNN",predict,y_test1)


#reshape for ML algorithms
y_train=np.argmax(y_train,axis=1)
y_test=np.argmax(y_test,axis=1)

X_train=X_train.reshape(X_train.shape[0],-1)
X_test=X_test.reshape(X_test.shape[0],-1)


#SVM
svm_cls=svm.SVC()
svm_cls.fit(X_train,y_train)

predict=svm_cls.predict(X_test)
calculateMetrics("SVM",predict,y_test)


#Decision Tree
dt_cls=DecisionTreeClassifier()
dt_cls.fit(X_train,y_train)

predict=dt_cls.predict(X_test)
calculateMetrics("Decision Tree",predict,y_test)


#Random Forest
rf_cls=RandomForestClassifier()
rf_cls.fit(X_train,y_train)

predict=rf_cls.predict(X_test)
calculateMetrics("Random Forest",predict,y_test)


#Severity Detection
def getSeverity(image_path):

    injury_type="Unable to detect"

    img=cv2.imread(image_path)

    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)

    lower_red=np.array([0,100,120])
    upper_red=np.array([15,255,255])

    mask=cv2.inRange(hsv,lower_red,upper_red)

    contours,_=cv2.findContours(mask.copy(),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)

    if len(contours)>0:

        red_area=max(contours,key=cv2.contourArea)

        x,y,w,h=cv2.boundingRect(red_area)

        if w>=100:
            injury_type="Major Severity"
        else:
            injury_type="Minor Severity"

        cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,255),2)

    return injury_type,img


def getRecommendation(label):

    with open("recommendation/"+label+".txt","rb") as file:
        data=file.read()

    return data.decode()


#Prediction function
def predict(image_path):

    image=cv2.imread(image_path)

    img=cv2.resize(image,(64,64))

    img=img.reshape(1,64,64,3)

    img=img.astype('float32')/255

    prediction=cnn_model.predict(img)

    prediction=np.argmax(prediction)

    injury_type,display_img=getSeverity(image_path)

    display_img=cv2.resize(display_img,(400,300))
    display_img=cv2.cvtColor(display_img,cv2.COLOR_BGR2RGB)

    recommendation=getRecommendation(labels[prediction])

    print("\nRecommendation Details")
    print(recommendation)

    cv2.putText(display_img,
                "Predicted : "+labels[prediction],
                (10,25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,(255,0,0),2)

    cv2.putText(display_img,
                "Injury : "+injury_type,
                (10,55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,(255,0,0),2)

    plt.figure(figsize=(6,4))
    plt.imshow(display_img)
    plt.axis('off')
    plt.show()


#TEST IMAGES
predict("testImages/1.jpg")
predict("testImages/4.jpg")
predict("testImages/10.jpg")
predict("testImages/9.jpg")
predict("testImages/17.jpg")
predict("testImages/18.jpg")