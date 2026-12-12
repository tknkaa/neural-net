package main

import (
	"fmt"
	"math"
	"os"

	"github.com/go-plot/plot"
)

func main() {
	mnist, _ := LoadMNIST("data")
	x_train, t_train, x_test, t_test := mnist.TrainImages, mnist.TrainLabels, mnist.TestImages, mnist.TestLabels
	printImage(x_train[0], t_train[0])
	printImage(x_test[1], t_test[1])
	network := init_network()
	x := []float64{1.0, 0.5}
	y := forward(network, x)
	fmt.Println("Output:", y)
}

func printImage(img []float64, label int) {
	fmt.Println("label:", label)
	for y := 0; y < 28; y++ {
		for x := 0; x < 28; x++ {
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

func init_network() map[string][][]float64 {
	network := make(map[string][][]float64)
	network["W1"] = [][]float64{
		{0.1, 0.3, 0.5},
		{0.2, 0.4, 0.6},
	}
	network["b1"] = [][]float64{{0.1, 0.2, 0.3}}

	network["W2"] = [][]float64{
		{0.1, 0.4},
		{0.2, 0.5},
		{0.3, 0.6},
	}
	network["b2"] = [][]float64{{0.1, 0.2}}

	network["W3"] = [][]float64{
		{0.1, 0.3},
		{0.2, 0.4},
	}
	network["b3"] = [][]float64{{0.1, 0.2}}

	return network
}

func forward(network map[string][][]float64, x []float64) []float64 {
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
	y := softmax(a3[0])
	return y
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
