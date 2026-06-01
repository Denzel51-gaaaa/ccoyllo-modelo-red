import * as tf from '@tensorflow/tfjs';

export function crearModelo() {
    const model = tf.sequential();

    // Capas Convolucionales y de Agrupamiento
    model.add(tf.layers.conv2d({
        inputShape: [150, 150, 3],
        filters: 32,
        kernelSize: 3,
        activation: 'relu'
    }));
    model.add(tf.layers.maxPooling2d({poolSize: 2, strides: 2}));

    model.add(tf.layers.conv2d({filters: 64, kernelSize: 3, activation: 'relu'}));
    model.add(tf.layers.maxPooling2d({poolSize: 2, strides: 2}));

    // Capas Densas
    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({units: 128, activation: 'relu'}));
    
    // Capa de salida (4 categorías)
    model.add(tf.layers.dense({units: 4, activation: 'softmax'}));

    return model;
}