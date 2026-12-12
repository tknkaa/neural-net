package main

import (
	"fmt"
	"math"
	"os"

	"github.com/go-plot/plot"
)

func main() {
	x, t := getData()
	network := init_network()
	batchSize := 100
	accuracyCnt := 0
	t_onehot := make([][]float64, len(t))
	for i := range t {
		t_onehot[i] = make([]float64, 10)
		t_onehot[i][t[i]] = 1.0
	}

	for i := 0; i < len(x); i += batchSize {
		x_batch := x[i : i+batchSize]
		y_batch := forward(network, x_batch)
		batchLoss := 0.0
		for j := range y_batch {
			for k := range y_batch[j] {
				batchLoss -= math.Log(y_batch[j][k]+1e-7) * t_onehot[i+j][k]
			}
			if argmax(y_batch[j]) == t[i+j] {
				accuracyCnt++
			}
		}
		fmt.Println("Batch Loss:", batchLoss/float64(batchSize))
	}

	fmt.Println("Accuracy:", float64(accuracyCnt)/float64(len(x)))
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

func getData() ([][]float64, []int) {
	mnist, _ := LoadMNIST("data")
	_, _, x_test, t_test := mnist.TrainImages, mnist.TrainLabels, mnist.TestImages, mnist.TestLabels
	return x_test, t_test
}

const initialWeight = 0.01

func init_network() map[string][][]float64 {
	network := make(map[string][][]float64)

	network["W1"] = make([][]float64, 784)
	for i := range network["W1"] {
		network["W1"][i] = make([]float64, 50)
		for j := range network["W1"][i] {
			network["W1"][i][j] = initialWeight
		}
	}

	network["b1"] = make([][]float64, 1)
	network["b1"][0] = make([]float64, 50)
	for j := range network["b1"][0] {
		network["b1"][0][j] = initialWeight
	}

	network["W2"] = make([][]float64, 50)
	for i := range network["W2"] {
		network["W2"][i] = make([]float64, 100)
		for j := range network["W2"][i] {
			network["W2"][i][j] = initialWeight
		}
	}

	network["b2"] = make([][]float64, 1)
	network["b2"][0] = make([]float64, 100)
	for j := range network["b2"][0] {
		network["b2"][0][j] = initialWeight
	}

	network["W3"] = make([][]float64, 100)
	for i := range network["W3"] {
		network["W3"][i] = make([]float64, 10)
		for j := range network["W3"][i] {
			network["W3"][i][j] = initialWeight
		}
	}

	network["b3"] = make([][]float64, 1)
	network["b3"][0] = make([]float64, 10)
	for j := range network["b3"][0] {
		network["b3"][0][j] = initialWeight
	}

	return network
}

func forward(network map[string][][]float64, x_batch [][]float64) [][]float64 {
	y := make([][]float64, len(x_batch))

	for i, x := range x_batch {
		y[i] = make([]float64, 10)
		w1 := network["W1"]
		b1 := network["b1"]
		a1 := matAdd(matMul([][]float64{x}, w1), b1)
		z1 := sigmoid(a1[0])

		w2 := network["W2"]
		b2 := network["b2"]
		a2 := matAdd(matMul([][]float64{z1}, w2), b2)
		z2 := sigmoid(a2[0])
		w3 := network["W3"]
		b3 := network["b3"]
		a3 := matAdd(matMul([][]float64{z2}, w3), b3)

		y[i] = softmax(a3[0])
	}
	return y
}

func printImage(img []float64, label int) {
	fmt.Println("label:", label)
	for y := range 28 {
		for x := range 28 {
			if img[y*28+x] > 0.5 {
				fmt.Print("#")
			} else {
				fmt.Print(".")
			}
		}
		fmt.Println()
	}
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

func step(x []float64) []int {
	y := []int{}
	for _, e := range x {
		if e > 0 {
			y = append(y, 1)
		} else {
			y = append(y, 0)
		}
	}
	return y
}

func saveAsPNG() {
	x := []float64{}
	l := -5.0
	for l < 5.0 {
		x = append(x, l)
		l += 0.1
	}
	y := sigmoid(x)

	fig, axs := plot.Subplots(1, 1)
	ax := axs[0][0]
	ax.Plot(x, y)

	f, _ := os.Create("image.png")
	fig.SavePNG(f)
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
