import numpy as np
from keras.models import Sequential
from keras.layers import Input, Conv1D, BatchNormalization, Activation, Dropout, Flatten, Dense
from matplotlib import pyplot as plt


def Model_TCN():
    # create model
    model = Sequential()

    trainX = np.random.randint(8, size=(1000, 8))
    trainY = np.random.randint(2, size=(1000, 2))
    model.add(Dense(12, input_dim=8, activation='relu'))
    model.add(Dense(8, activation='relu'))
    model.add(Dense(2, activation='sigmoid'))
    # Example usage
    input_shape = (1, trainX.shape[1])
    num_classes = trainY.shape[-1]
    # Compile model
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    # Fit the model
    history = model.fit(trainX, trainY, validation_split=0.75, epochs=1000, batch_size=10, verbose=0)
    history1 = model.fit(trainX, trainY, validation_split=0.25, epochs=1000, batch_size=10, verbose=0)
    # list all data in history
    print(history.history.keys())
    # summarize history for accuracy
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['loss'])
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.legend(['Accuracy', 'Loss'], loc='upper left')

    plt.title('Testing Result')
    path1 = "./Results/Testing_Accuracy.png"
    plt.savefig(path1)
    plt.show()

    print(history1.history.keys())
    # summarize history for accuracy
    plt.plot(history1.history['accuracy'])
    plt.plot(history.history['loss'])
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.legend(['Accuracy', 'Loss'], loc='upper left')

    plt.title('Training Result')
    path1 = "./Results/Training_Accuracy.png"
    plt.savefig(path1)
    plt.show()
    plt.show()


if __name__ == '__main__':
        data = np.load('Image.npy', allow_pickle=True)
        Tar = np.load('Target.npy', allow_pickle=True)
