package main

import "math/rand/v2"

type Params struct {
	W1 [][]float64
	b1 [][]float64
	W2 [][]float64
	b2 [][]float64
}

type Layers struct {
	affine1 affineLayer
	relu1   reluLayer
	affine2 affineLayer
}

type TwoLayerNet struct {
	params    Params
	layers    Layers
	lastLayer softmaxWithLossLayer
}

func NewTwoLayerNet(inputSize, hiddenSize, outputSize int) *TwoLayerNet {
	net := &TwoLayerNet{}

	net.params.W1 = make([][]float64, inputSize)
	for i := range net.params.W1 {
		net.params.W1[i] = make([]float64, hiddenSize)
		for j := range net.params.W1[i] {
			net.params.W1[i][j] = rand.NormFloat64() * 0.01
		}
	}

	net.params.b1 = make([][]float64, 1)
	net.params.b1[0] = make([]float64, hiddenSize)
	for j := range net.params.b1[0] {
		net.params.b1[0][j] = rand.NormFloat64() * 0.01
	}

	net.params.W2 = make([][]float64, hiddenSize)
	for i := range net.params.W2 {
		net.params.W2[i] = make([]float64, outputSize)
		for j := range net.params.W2[i] {
			net.params.W2[i][j] = rand.NormFloat64() * 0.01
		}
	}

	net.params.b2 = make([][]float64, 1)
	net.params.b2[0] = make([]float64, outputSize)
	for j := range net.params.b2[0] {
		net.params.b2[0][j] = rand.NormFloat64() * 0.01
	}

	net.layers.affine1 = *newAffineLayer(net.params.W1, net.params.b1[0])
	net.layers.relu1 = *newReluLayer()
	net.layers.affine2 = *newAffineLayer(net.params.W2, net.params.b2[0])
	net.lastLayer = *newSoftmaxWithLossLayer()

	return net
}

func (net *TwoLayerNet) predict(xBatch [][]float64) [][]float64 {
	a1 := net.layers.affine1.forward(xBatch)
	z1 := net.layers.relu1.forward(a1)
	return net.layers.affine2.forward(z1)
}

func (net *TwoLayerNet) loss(xBatch [][]float64, tOneHot [][]float64) float64 {
	logits := net.predict(xBatch)
	return net.lastLayer.forward(logits, tOneHot)
}

func (net *TwoLayerNet) accuracy(xBatch [][]float64, t []int) float64 {
	yBatch := net.predict(xBatch)
	correctCount := 0
	for i, y := range yBatch {
		predictedLabel := argmax(y)
		if predictedLabel == t[i] {
			correctCount++
		}
	}
	return float64(correctCount) / float64(len(t))
}

type Grads struct {
	dW1 [][]float64
	db1 [][]float64
	dW2 [][]float64
	db2 [][]float64
}

func (net *TwoLayerNet) grad(xBatch [][]float64, tOneHot [][]float64) Grads {
	net.loss(xBatch, tOneHot)

	dout := net.lastLayer.backward()
	dout, dW2, db2 := net.layers.affine2.backward(dout)
	dout = net.layers.relu1.backward(dout)
	_, dW1, db1 := net.layers.affine1.backward(dout)

	return Grads{
		dW1: dW1,
		db1: [][]float64{db1},
		dW2: dW2,
		db2: [][]float64{db2},
	}
}
