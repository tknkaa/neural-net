package main

import (
	"fmt"
	"log"
	"math"
	"math/rand/v2"
)

func main() {
	// load MNIST dataset
	mnist, err := LoadMNIST("data")
	if err != nil {
		log.Fatal(err)
	}
	x_train, t_train, x_test, t_test := mnist.TrainImages, mnist.TrainLabels, mnist.TestImages, mnist.TestLabels

	// hyperparameters
	itersNum := 6000
	trainSize := len(x_train)
	batchSize := 100
	learningRate := 0.1
	iterPerEpoch := int(math.Max(float64(trainSize/batchSize), 1))

	net := NewTwoLayerNet(784, 100, 10)

	for i := range itersNum {
		batchMask := make([]int, batchSize)
		for j := range batchMask {
			batchMask[j] = rand.IntN(trainSize)
		}

		xBatch := make([][]float64, batchSize)
		tBatch := make([][]float64, batchSize)
		for j, idx := range batchMask {
			xBatch[j] = x_train[idx]
			tOneHot := make([]float64, 10)
			tOneHot[t_train[idx]] = 1.0
			tBatch[j] = tOneHot
		}

		grads := net.grad(xBatch, tBatch)

		for r := range net.params.W1 {
			for c := range net.params.W1[r] {
				net.params.W1[r][c] -= learningRate * grads.dW1[r][c]
			}
		}
		for c := range net.params.b1[0] {
			net.params.b1[0][c] -= learningRate * grads.db1[0][c]
		}
		for r := range net.params.W2 {
			for c := range net.params.W2[r] {
				net.params.W2[r][c] -= learningRate * grads.dW2[r][c]
			}
		}
		for c := range net.params.b2[0] {
			net.params.b2[0][c] -= learningRate * grads.db2[0][c]
		}
		loss := net.loss(xBatch, tBatch)
		fmt.Println("loss:", loss)
		if i%iterPerEpoch == 0 {
			trainAcc := net.accuracy(x_train, t_train)
			testAcc := net.accuracy(x_test, t_test)
			fmt.Println("train acc:", trainAcc)
			fmt.Println("test acc:", testAcc)
		}
	}
}

func argmax(x []float64) int {
	maxIndex := 0
	for i, e := range x {
		if e > x[maxIndex] {
			maxIndex = i
		}
	}
	return maxIndex
}

func softmax(x []float64) []float64 {
	max := x[0]
	for _, e := range x {
		if e > max {
			max = e
		}
	}

	expSum := 0.0
	for i := range x {
		x[i] = math.Exp(x[i] - max)
		expSum += x[i]
	}

	for i := range x {
		x[i] /= expSum
	}

	return x
}
