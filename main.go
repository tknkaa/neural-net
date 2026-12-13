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
	itersNum := 100
	trainSize := len(x_train)
	batchSize := 100
	learningRate := 0.1
	// momentum := 0.9
	iterPerEpoch := int(math.Max(float64(trainSize/batchSize), 1))

	net := NewTwoLayerNet(784, 100, 10)
	// 0.166 after 100 iterations
	// optimizer := OptimizerMomentum(learningRate, momentum)
	// 0.921 after 100 iterations
	optimizer := OptimizerSGD(learningRate)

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
		params := &net.params

		optimizer.Update(params, grads)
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

type Momentum struct {
	LearningRate float64
	Momentum     float64
	VW1          [][]float64
	Vb1          [][]float64
	VW2          [][]float64
	Vb2          [][]float64
}

func OptimizerMomentum(learningRate, momentum float64) *Momentum {
	return &Momentum{
		LearningRate: learningRate,
		Momentum:     momentum,
	}
}

func (m *Momentum) Update(params *Params, grads Grads) {
	if m.VW1 == nil {
		m.VW1 = make([][]float64, len(params.W1))
		for i := range m.VW1 {
			m.VW1[i] = make([]float64, len(params.W1[i]))
		}
	}
	if m.Vb1 == nil {
		m.Vb1 = make([][]float64, 1)
		m.Vb1[0] = make([]float64, len(params.b1[0]))
	}
	if m.VW2 == nil {
		m.VW2 = make([][]float64, len(params.W2))
		for i := range m.VW2 {
			m.VW2[i] = make([]float64, len(params.W2[i]))
		}
	}
	if m.Vb2 == nil {
		m.Vb2 = make([][]float64, 1)
		m.Vb2[0] = make([]float64, len(params.b2[0]))
	}

	for r := range params.W1 {
		for c := range params.W1[r] {
			m.VW1[r][c] = m.Momentum*m.VW1[r][c] - m.LearningRate*grads.dW1[r][c]
			params.W1[r][c] += m.VW1[r][c]
		}
	}
	for c := range params.b1[0] {
		m.Vb1[0][c] = m.Momentum*m.Vb1[0][c] - m.LearningRate*grads.db1[0][c]
		params.b1[0][c] += m.Vb1[0][c]
	}
	for r := range params.W2 {
		for c := range params.W2[r] {
			m.VW2[r][c] = m.Momentum*m.VW2[r][c] - m.LearningRate*grads.dW2[r][c]
			params.W2[r][c] += m.VW2[r][c]
		}
	}
	for c := range params.b2[0] {
		m.Vb2[0][c] = m.Momentum*m.Vb2[0][c] - m.LearningRate*grads.db2[0][c]
		params.b2[0][c] += m.Vb2[0][c]
	}
}

type SGD struct {
	LearningRate float64
}

func OptimizerSGD(learningRate float64) *SGD {
	return &SGD{LearningRate: learningRate}
}

func (s *SGD) Update(params *Params, grads Grads) {
	for r := range params.W1 {
		for c := range params.W1[r] {
			params.W1[r][c] -= s.LearningRate * grads.dW1[r][c]
		}
	}
	for c := range params.b1[0] {
		params.b1[0][c] -= s.LearningRate * grads.db1[0][c]
	}
	for r := range params.W2 {
		for c := range params.W2[r] {
			params.W2[r][c] -= s.LearningRate * grads.dW2[r][c]
		}
	}
	for c := range params.b2[0] {
		params.b2[0][c] -= s.LearningRate * grads.db2[0][c]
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
