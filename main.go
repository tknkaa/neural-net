package main

import (
	"fmt"
	"math"
	"math/rand/v2"
)

func main() {
	// load MNIST dataset
	mnist, _ := LoadMNIST("data")
	x_train, t_train, x_test, t_test := mnist.TrainImages, mnist.TrainLabels, mnist.TestImages, mnist.TestLabels

	// hyperparameters
	itersNum := 100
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

		dW1, db1, dW2, db2 := net.grad(xBatch, tBatch)

		for i := range net.W1 {
			for j := range net.W1[i] {
				net.W1[i][j] -= learningRate * dW1[i][j]
			}
		}
		for i := range net.b1[0] {
			net.b1[0][i] -= learningRate * db1[0][i]
		}
		for i := range net.W2 {
			for j := range net.W2[i] {
				net.W2[i][j] -= learningRate * dW2[i][j]
			}
		}
		for i := range net.b2[0] {
			net.b2[0][i] -= learningRate * db2[0][i]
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

func matAdd(a [][]float64, b [][]float64) [][]float64 {
	if len(a) != len(b) || len(a[0]) != len(b[0]) {
		panic("matrix dimensions do not match for addition")
	}
	result := make([][]float64, len(a))
	for i := range result {
		result[i] = make([]float64, len(a[0]))
		for j := range result[i] {
			result[i][j] = a[i][j] + b[i][j]
		}
	}
	return result
}

func sigmoid(x []float64) []float64 {
	y := []float64{}
	for _, e := range x {
		y = append(y, 1/(1+math.Exp(-e)))
	}
	return y
}

func matMul(a, b [][]float64) [][]float64 {
	if len(a[0]) != len(b) {
		panic("matrix dimensions do not match for multiplication")
	}
	result := make([][]float64, len(a))
	for i := range result {
		result[i] = make([]float64, len(b[0]))
		for j := range result[i] {
			for k := range a[0] {
				result[i][j] += a[i][k] * b[k][j]
			}
		}
	}
	return result
}
