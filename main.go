package main

import (
	"fmt"
	"math"
	"os"

	"github.com/go-plot/plot"
)

func main() {
	a := [][]float64{
		{1, 2},
		{3, 4},
	}
	b := [][]float64{
		{5, 6},
		{7, 8},
	}
	fmt.Println("a:", a)
	fmt.Println("b:", b)
	fmt.Println("a * b:", matMul(a, b))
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
