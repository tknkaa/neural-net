package main

import (
	"math"
	"math/rand/v2"
)

type TwoLayerNet struct {
	W1 [][]float64
	b1 [][]float64
	W2 [][]float64
	b2 [][]float64

	inputSize  int
	hiddenSize int
	outputSize int
}

func NewTwoLayerNet(inputSize, hiddenSize, outputSize int) *TwoLayerNet {
	net := &TwoLayerNet{
		inputSize:  inputSize,
		hiddenSize: hiddenSize,
		outputSize: outputSize,
	}

	net.W1 = make([][]float64, inputSize)
	for i := range net.W1 {
		net.W1[i] = make([]float64, hiddenSize)
		for j := range net.W1[i] {
			net.W1[i][j] = rand.Float64()
		}
	}

	net.b1 = make([][]float64, 1)
	net.b1[0] = make([]float64, hiddenSize)
	for j := range net.b1[0] {
		net.b1[0][j] = rand.Float64()
	}

	net.W2 = make([][]float64, hiddenSize)
	for i := range net.W2 {
		net.W2[i] = make([]float64, outputSize)
		for j := range net.W2[i] {
			net.W2[i][j] = rand.Float64()
		}
	}

	net.b2 = make([][]float64, 1)
	net.b2[0] = make([]float64, outputSize)
	for j := range net.b2[0] {
		net.b2[0][j] = rand.Float64()
	}

	return net
}

func (net *TwoLayerNet) predict(xBatch [][]float64) [][]float64 {
	yBatch := make([][]float64, len(xBatch))
	for i, x := range xBatch {
		a1 := matMul([][]float64{x}, net.W1)
		a1 = matAdd(a1, net.b1)
		z1 := sigmoid(a1[0])

		a2 := matMul([][]float64{z1}, net.W2)
		a2 = matAdd(a2, net.b2)
		y := softmax(a2[0])
		yBatch[i] = y
	}
	return yBatch
}

func (net *TwoLayerNet) loss(xBatch [][]float64, tOneHot [][]float64) float64 {
	yBatch := net.predict(xBatch)
	loss := 0.0
	for i, y := range yBatch {
		for j := range y {
			loss += -tOneHot[i][j] * math.Log(y[j]+1e-7)
		}
	}
	return loss / float64(len(xBatch))
}

func (net *TwoLayerNet) accuracy(xBatch [][]float64, t []int) float64 {
	correct := 0
	yBatch := net.predict(xBatch)
	for i, y := range yBatch {
		predicted := argmax(y)
		if predicted == t[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(xBatch))
}

func (net *TwoLayerNet) grad(xBatch [][]float64, tOneHot [][]float64) (dW1 [][]float64, db1 [][]float64, dW2 [][]float64, db2 [][]float64) {
	// 初期化
	dW1 = make([][]float64, net.inputSize)
	for i := range dW1 {
		dW1[i] = make([]float64, net.hiddenSize)
	}

	db1 = make([][]float64, 1)
	db1[0] = make([]float64, net.hiddenSize)

	dW2 = make([][]float64, net.hiddenSize)
	for i := range dW2 {
		dW2[i] = make([]float64, net.outputSize)
	}

	db2 = make([][]float64, 1)
	db2[0] = make([]float64, net.outputSize)

	// 勾配の計算

	h := 1e-4

	for i := range net.W1 {
		for j := range net.W1[i] {
			tmpVal := net.W1[i][j]
			net.W1[i][j] = tmpVal + h
			lossPlusH := net.loss(xBatch, tOneHot)

			net.W1[i][j] = tmpVal - h
			lossMinusH := net.loss(xBatch, tOneHot)

			dW1[i][j] = (lossPlusH - lossMinusH) / (2 * h)
			net.W1[i][j] = tmpVal
		}
	}

	for j := range net.b1[0] {
		tmpVal := net.b1[0][j]
		net.b1[0][j] = tmpVal + h
		lossPlusH := net.loss(xBatch, tOneHot)

		net.b1[0][j] = tmpVal - h
		lossMinusH := net.loss(xBatch, tOneHot)

		db1[0][j] = (lossPlusH - lossMinusH) / (2 * h)
		net.b1[0][j] = tmpVal
	}

	for i := range net.W2 {
		for j := range net.W2[i] {
			tmpVal := net.W2[i][j]
			net.W2[i][j] = tmpVal + h
			lossPlusH := net.loss(xBatch, tOneHot)

			net.W2[i][j] = tmpVal - h
			lossMinusH := net.loss(xBatch, tOneHot)

			dW2[i][j] = (lossPlusH - lossMinusH) / (2 * h)
			net.W2[i][j] = tmpVal
		}
	}

	for j := range net.b2[0] {
		tmpVal := net.b2[0][j]
		net.b2[0][j] = tmpVal + h
		lossPlusH := net.loss(xBatch, tOneHot)

		net.b2[0][j] = tmpVal - h
		lossMinusH := net.loss(xBatch, tOneHot)

		db2[0][j] = (lossPlusH - lossMinusH) / (2 * h)
		net.b2[0][j] = tmpVal
	}

	return dW1, db1, dW2, db2
}
