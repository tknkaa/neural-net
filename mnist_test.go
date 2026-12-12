package main

import "testing"

func TestLoadMNIST(t *testing.T) {
	m, err := LoadMNIST("data")
	if err != nil {
		t.Fatal(err)
	}
	if len(m.TrainImages) != 60000 || len(m.TrainLabels) != 60000 {
		t.Fatalf("train size: %d images, %d labels", len(m.TrainImages), len(m.TrainLabels))
	}
	if len(m.TestImages) != 10000 || len(m.TestLabels) != 10000 {
		t.Fatalf("test size: %d images, %d labels", len(m.TestImages), len(m.TestLabels))
	}
	if len(m.TrainImages[0]) != 784 {
		t.Fatalf("image size: %d", len(m.TrainImages[0]))
	}
	if m.TrainLabels[0] != 5 {
		t.Fatalf("first label: %d", m.TrainLabels[0])
	}
}
