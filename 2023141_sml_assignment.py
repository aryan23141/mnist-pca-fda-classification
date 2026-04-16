import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

#LOADING MNIST DATASET
print("loading mnist dataset")
mnist = fetch_openml('mnist_784',version=1, as_frame=False)#first we fetch mnist dataset,784 becuase each image has 28x28 pixels and 28 x 28=784,as_frame=false becuase we want the dataset as numpy array and not in dataframe,version 1 is just name of the verison,it has no as such meaning and is irrelevant
X=mnist.data #X is a numpy array with 70,000 rows as no of images and each image has a vector array of lenth 784
Y=mnist.target.astype(int)#Y contains the labels which are are initially strings and later we convert it to integers through astype(int) function,These labels are for representing the image.
mask=(Y==0)|(Y==1)|(Y==2) #now we perform masking,we keep only those images whose labels are 0,1 and 2
X=X[mask]#we remove those images who not have labels as 0,1 or 2
Y=Y[mask]#same for y
X=X/255.0#this is called normalisation we divide each pixel value by 255.0,this helps in efficiency
#SPLITTING THE DATASET INTO TRAINIGN AND TESTING DATSETS
X_train,X_test,y_train,y_test=train_test_split(#train_test_split function is from scikit-learn library
    X,Y,test_size=0.5,stratify=Y,random_state=42#training data is used for training the model and testing dataset is used for evaluating the model
)#function split (X,Y) into (X_train,X_test,y_train,y_test) x are the images and y are the labs,test_size=0.5 means 50 percent training data and 50 percent testing data so probably 35,000 images for trainign and 35,000 images for testing,radnom_state =42 means that everytime i run the code it will be same split otherwise it will be diff split everytime
def sample_100s(X, y):
    X_new = []
    y_new = []
    for c in [0,1,2]:
        idx = np.where(y == c)[0]
        idx = np.random.choice(idx, 100, replace=False)
        X_new.append(X[idx])
        y_new.append(y[idx])
    return np.vstack(X_new),np.hstack(y_new)
X_train, y_train = sample_100s(X_train, y_train)
X_test, y_test = sample_100s(X_test, y_test)

print("train shape is:-", X_train.shape)
print("test shape is", X_test.shape)
#PCA
X_train = X_train.T #after transposing
X_test = X_test.T#transposing the test set
mu = np.mean(X_train,axis=1,keepdims=True)
Xc = X_train-mu
S = (Xc @ Xc.T)/(Xc.shape[1] - 1)
eigvals,eigvecs=np.linalg.eigh(S)
idx = np.argsort(eigvals)[::-1]
eigvals=eigvals[idx]
eigvecs=eigvecs[:, idx]
variance=eigvals/np.sum(eigvals)#variance
cum_variance = np.cumsum(variance)
k = min(50, np.where(cum_variance>=0.95)[0][0] + 1)
print("pca components:", k)
Up=eigvecs[:, :k]
# PCA projection
Y_train = Up.T@Xc
X_test_c = X_test - mu
Y_test = Up.T@X_test_c
#RECONSTRUCTION
X_reconstruction = Up@Y_train+mu
mse = np.mean((X_train - X_reconstruction)**2)
print("Reconstruction MSE:", mse)
plt.figure(figsize=(8,4))
for i in range(5):
    plt.subplot(2,5,i+1)
    plt.imshow(X_train[:,i].reshape(28,28), cmap="gray")
    plt.axis("off")

    plt.subplot(2,5,i+6)
    plt.imshow(X_reconstruction[:,i].reshape(28,28),cmap="gray")
    plt.axis("off")

plt.tight_layout()
plt.show()

print("now we will do FDA")

#FDA

classes=[0,1,2]

mu_global=np.mean(Y_train,axis=1,keepdims=True)
dim = Y_train.shape[0]
SB=np.zeros((dim,dim))
SW=np.zeros((dim,dim))
for c in classes:
    X_class = Y_train[:, y_train == c]
    mu_c = np.mean(X_class, axis=1, keepdims=True)
    Nc = X_class.shape[1]
    SB += Nc * (mu_c - mu_global) @ (mu_c - mu_global).T
    for i in range(Nc):
        diff = X_class[:,i].reshape(-1,1) - mu_c
        SW += diff @ diff.T
SW+=1e-6 * np.eye(dim)
eigvals_fda,eigvecs_fda=np.linalg.eig(np.linalg.pinv(SW) @ SB)
idx=np.argsort(eigvals_fda)[::-1]
W=eigvecs_fda[:, idx[:2]]
Z_train=np.real(W.T @ Y_train)
Z_test=np.real(W.T @ Y_test)

#now LDA
n_features=Z_train.shape[0]
means={}
priors={}
for c in classes:
    Xc=Z_train[:, y_train == c]
    means[c]=np.mean(Xc, axis=1).reshape(-1,1)
    priors[c]=Xc.shape[1]/Z_train.shape[1]
Sigma = np.zeros((n_features,n_features))
for c in classes:
    Xc = Z_train[:, y_train == c]
    mu = means[c]
    for i in range(Xc.shape[1]):
        diff = Xc[:,i].reshape(-1,1) - mu
        Sigma += diff @ diff.T
Sigma = Sigma / Z_train.shape[1]
Sigma_inv = np.linalg.pinv(Sigma)

def lda_predict(Z):
    preds = []
    for i in range(Z.shape[1]):
     x = Z[:,i].reshape(-1,1)
     scores = []
     for c in classes:
            mu = means[c]
            g = (x.T @ Sigma_inv @ mu
                - 0.5 * mu.T @ Sigma_inv @ mu
                + np.log(priors[c])
            )
            scores.append(g.item())
     preds.append(classes[np.argmax(scores)])
    return np.array(preds)
train_pred_lda=lda_predict(Z_train)
test_pred_lda=lda_predict(Z_test)
covs={}
for c in classes:
    Xc=Z_train[:, y_train == c]
    mu=means[c]
    cov=np.zeros((n_features,n_features))
    for i in range(Xc.shape[1]):
        diff=Xc[:,i].reshape(-1,1) - mu
        cov+=diff @ diff.T
    cov=cov/Xc.shape[1]
    cov += 1e-6*np.eye(n_features)
    covs[c] = cov
def qda_predict(Z):
     preds = []
     for i in range(Z.shape[1]):
       x = Z[:,i].reshape(-1,1)
       scores = []
       for c in classes:
            mu = means[c]
            cov = covs[c]
            inv_cov = np.linalg.pinv(cov)
            term1 = -0.5 * np.log(np.linalg.det(cov))
            diff = x - mu
            term2 = -0.5 * (diff.T @ inv_cov @ diff)
            term3 = np.log(priors[c])
            g = term1 + term2 + term3
            scores.append(g.item())
       preds.append(classes[np.argmax(scores)])
       return np.array(preds)
train_pred_qda = qda_predict(Z_train)
test_pred_qda = qda_predict(Z_test)
#PRINTING ACCURACY
def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)
print("\n  LDA train accuracy:", accuracy(y_train, train_pred_lda))
print(" LDA test accuracy:", accuracy(y_test, test_pred_lda))
print("\  nQDA train accuracy:", accuracy(y_train, train_pred_qda))
print("QDA test accuracy:", accuracy(y_test, test_pred_qda))
#PLOTTING FDA
plt.figure()
for c in classes:
    idx = np.where(y_train == c)[0]
    plt.scatter(
        Z_train[0,idx],
        Z_train[1,idx],
        label=f"Class {c}"
    )
plt.legend()
plt.title("FDA Projection")
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.show(block=False)
plt.pause(3)
plt.close()