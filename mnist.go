package main

import (
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
)

const mnistBaseURL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

type MNIST struct {
	TrainImages [][]float64
	TrainLabels []int
	TestImages  [][]float64
	TestLabels  []int
}

func LoadMNIST(dir string) (*MNIST, error) {
	files := []string{
		"train-images-idx3-ubyte.gz",
		"train-labels-idx1-ubyte.gz",
		"t10k-images-idx3-ubyte.gz",
		"t10k-labels-idx1-ubyte.gz",
	}
	for _, f := range files {
		if err := downloadIfMissing(dir, f); err != nil {
			return nil, err
		}
	}

	trainImages, err := readImages(filepath.Join(dir, files[0]))
	if err != nil {
		return nil, err
	}
	trainLabels, err := readLabels(filepath.Join(dir, files[1]))
	if err != nil {
		return nil, err
	}
	testImages, err := readImages(filepath.Join(dir, files[2]))
	if err != nil {
		return nil, err
	}
	testLabels, err := readLabels(filepath.Join(dir, files[3]))
	if err != nil {
		return nil, err
	}
	return &MNIST{trainImages, trainLabels, testImages, testLabels}, nil
}

func downloadIfMissing(dir, name string) error {
	path := filepath.Join(dir, name)
	if _, err := os.Stat(path); err == nil {
		return nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	resp, err := http.Get(mnistBaseURL + name)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download %s: %s", name, resp.Status)
	}
	out, err := os.Create(path)
	if err != nil {
		return err
	}
	defer out.Close()
	_, err = io.Copy(out, resp.Body)
	return err
}

func openGzip(path string) (*gzip.Reader, func(), error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	gz, err := gzip.NewReader(f)
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	return gz, func() { gz.Close(); f.Close() }, nil
}

// Images are flattened to 784 values normalized to [0, 1].
func readImages(path string) ([][]float64, error) {
	r, closeFn, err := openGzip(path)
	if err != nil {
		return nil, err
	}
	defer closeFn()

	var header [4]uint32
	if err := binary.Read(r, binary.BigEndian, &header); err != nil {
		return nil, err
	}
	if header[0] != 2051 {
		return nil, fmt.Errorf("%s: bad magic number %d", path, header[0])
	}
	count, size := int(header[1]), int(header[2]*header[3])

	raw := make([]byte, count*size)
	if _, err := io.ReadFull(r, raw); err != nil {
		return nil, err
	}
	images := make([][]float64, count)
	for i := range images {
		img := make([]float64, size)
		for j := range img {
			img[j] = float64(raw[i*size+j]) / 255.0
		}
		images[i] = img
	}
	return images, nil
}

func readLabels(path string) ([]int, error) {
	r, closeFn, err := openGzip(path)
	if err != nil {
		return nil, err
	}
	defer closeFn()

	var header [2]uint32
	if err := binary.Read(r, binary.BigEndian, &header); err != nil {
		return nil, err
	}
	if header[0] != 2049 {
		return nil, fmt.Errorf("%s: bad magic number %d", path, header[0])
	}
	raw := make([]byte, header[1])
	if _, err := io.ReadFull(r, raw); err != nil {
		return nil, err
	}
	labels := make([]int, len(raw))
	for i, b := range raw {
		labels[i] = int(b)
	}
	return labels, nil
}
