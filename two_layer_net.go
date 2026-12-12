package main

import "math/rand/v2"

type TwoLayerNet struct {
	W1 [][]float64
	b1 [][]float64
	W2 [][]float64
	b2 [][]float64

	affine1   affineLayer
	relu1     reluLayer
	affine2   affineLayer
	lastLayer softmaxWithLossLayer
}

func NewTwoLayerNet(inputSize, hiddenSize, outputSize int) *TwoLayerNet {
	net := &TwoLayerNet{}

	net.W1 = make([][]float64, inputSize)
	for i := range net.W1 {
		net.W1[i] = make([]float64, hiddenSize)
		for j := range net.W1[i] {
			net.W1[i][j] = rand.NormFloat64() * 0.01
		}
	}

	net.b1 = make([][]float64, 1)
	net.b1[0] = make([]float64, hiddenSize)
	for j := range net.b1[0] {
		net.b1[0][j] = rand.NormFloat64() * 0.01
	}

	net.W2 = make([][]float64, hiddenSize)
	for i := range net.W2 {
		net.W2[i] = make([]float64, outputSize)
		for j := range net.W2[i] {
			net.W2[i][j] = rand.NormFloat64() * 0.01
		}
	}

	net.b2 = make([][]float64, 1)
	net.b2[0] = make([]float64, outputSize)
	for j := range net.b2[0] {
		net.b2[0][j] = rand.NormFloat64() * 0.01
	}

	net.affine1 = *newAffineLayer(net.W1, net.b1[0])
	net.relu1 = *newReluLayer()
	net.affine2 = *newAffineLayer(net.W2, net.b2[0])
	net.lastLayer = *newSoftmaxWithLossLayer()

	return net
}

func (net *TwoLayerNet) predict(xBatch [][]float64) [][]float64 {
	a1 := net.affine1.forward(xBatch)
	z1 := net.relu1.forward(a1)
	return net.affine2.forward(z1)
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

func (net *TwoLayerNet) grad(xBatch [][]float64, tOneHot [][]float64) ([][]float64, [][]float64, [][]float64, [][]float64) {
	net.loss(xBatch, tOneHot)

	dout := net.lastLayer.backward()
	dout, dW2, db2 := net.affine2.backward(dout)
	dout = net.relu1.backward(dout)
	_, dW1, db1 := net.affine1.backward(dout)

	return dW1, [][]float64{db1}, dW2, [][]float64{db2}
}
