package main

import "math"

type mulLayer struct {
	x float64
	y float64
}

func newMulLayer() *mulLayer {
	return &mulLayer{}
}

func (l *mulLayer) forward(x, y float64) float64 {
	l.x = x
	l.y = y
	return x * y
}

func (l *mulLayer) backward(dout float64) (dx, dy float64) {
	dx = dout * l.y
	dy = dout * l.x
	return dx, dy
}

type addLayer struct {
}

func newAddLayer() *addLayer {
	return &addLayer{}
}

func (l *addLayer) forward(x, y float64) float64 {
	return x + y
}

func (l *addLayer) backward(dout float64) (dx, dy float64) {
	dx = dout * 1
	dy = dout * 1
	return dx, dy
}

type reluLayer struct {
	mask [][]bool
}

func newReluLayer() *reluLayer {
	return &reluLayer{}
}

func (l *reluLayer) forward(x [][]float64) [][]float64 {
	l.mask = make([][]bool, len(x))
	out := make([][]float64, len(x))
	for i := range x {
		l.mask[i] = make([]bool, len(x[i]))
		out[i] = make([]float64, len(x[i]))
		for j, v := range x[i] {
			if v <= 0 {
				l.mask[i][j] = true
			} else {
				out[i][j] = v
			}
		}
	}
	return out
}

func (l *reluLayer) backward(dout [][]float64) [][]float64 {
	dx := make([][]float64, len(dout))
	for i := range dout {
		dx[i] = make([]float64, len(dout[i]))
		for j, v := range dout[i] {
			if !l.mask[i][j] {
				dx[i][j] = v
			}
		}
	}
	return dx
}

type sigmoidLayer struct {
	out float64
}

func newSigmoidLayer() *sigmoidLayer {
	return &sigmoidLayer{}
}

func (l *sigmoidLayer) forward(x float64) float64 {
	l.out = 1 / (1 + math.Exp(-x))
	return l.out
}

func (l *sigmoidLayer) backward(dout float64) float64 {
	dx := dout * l.out * (1 - l.out)
	return dx
}

type affineLayer struct {
	w      [][]float64
	b      []float64
	xBatch [][]float64
}

func newAffineLayer(w [][]float64, b []float64) *affineLayer {
	return &affineLayer{
		w: w,
		b: b,
	}
}

func (l *affineLayer) forward(xBatch [][]float64) [][]float64 {
	l.xBatch = xBatch
	n := len(xBatch)
	m := len(xBatch[0])
	k := len(l.w[0])
	out := make([][]float64, n)
	for i := range n {
		out[i] = make([]float64, k)
		for j := range k {
			for p := range m {
				out[i][j] += xBatch[i][p] * l.w[p][j]
			}
			out[i][j] += l.b[j]
		}
	}
	return out
}

func (l *affineLayer) backward(dout [][]float64) ([][]float64, [][]float64, []float64) {
	n := len(l.xBatch)
	m := len(l.xBatch[0])
	k := len(l.w[0])
	dx := make([][]float64, n)
	for i := range n {
		dx[i] = make([]float64, m)
		for j := range m {
			for p := range k {
				dx[i][j] += dout[i][p] * l.w[j][p]
			}
		}
	}
	dw := make([][]float64, m)
	for i := range m {
		dw[i] = make([]float64, k)
		for j := range k {
			for p := range n {
				dw[i][j] += l.xBatch[p][i] * dout[p][j]
			}
		}
	}

	db := make([]float64, k)
	for j := range k {
		for i := range n {
			db[j] += dout[i][j]
		}
	}
	return dx, dw, db
}

type softmaxWithLossLayer struct {
	yBatch  [][]float64
	tOneHot [][]float64
}

func newSoftmaxWithLossLayer() *softmaxWithLossLayer {
	return &softmaxWithLossLayer{}
}

func (l *softmaxWithLossLayer) forward(xBatch [][]float64, tOneHot [][]float64) float64 {
	l.tOneHot = tOneHot
	loss := 0.0
	l.yBatch = l.yBatch[:0]
	for _, x := range xBatch {
		l.yBatch = append(l.yBatch, softmax(x))
	}

	for n, y := range l.yBatch {
		for i := range y {
			loss -= l.tOneHot[n][i] * math.Log(y[i]+1e-7)
		}
	}
	return loss / float64(len(xBatch))
}

func (l *softmaxWithLossLayer) backward() [][]float64 {
	dxBatch := make([][]float64, len(l.yBatch))
	for i := range l.yBatch {
		dxBatch[i] = make([]float64, len(l.yBatch[i]))
		for j := range l.yBatch[i] {
			dxBatch[i][j] = (l.yBatch[i][j] - l.tOneHot[i][j]) / float64(len(l.yBatch))
		}
	}
	return dxBatch
}
