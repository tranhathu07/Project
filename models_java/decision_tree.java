package models_java;

import java.util.*;

public class decision_tree {
    private Node root;
    private int maxDepth;
    public decision_tree(int maxDepth) {
        this.maxDepth = maxDepth;
    }
    static class Node{
        int index;
        int label = Integer.MIN_VALUE;
        Node left;
        Node right;
        double threshold;
        double significant;
        public Node(int index,double threshold,double significant){
            this.index = index;
            this.threshold = threshold;
            this. significant  = significant;
        }
        public Node(int label){
            this.label = label;
        }

    }
    public double[] prob(List<Integer> labels){
        int n = labels.size();
        List<Integer> y = new ArrayList<>();
        for(int nhan:labels){
            if (!y.contains(nhan)){
                y.add(nhan);
            }
        }
        double[] count = new double[y.size()];
        for(int i = 0; i< y.size(); i++){
            for(int nhan:labels){
                if(nhan == y.get(i)){
                    count[i] ++;
                }
            }
            count[i]/=n;
        }
        return count;


    }
    public double giniImpurity(List<Integer> labels){
        
        double[] count = prob(labels);
        double tong=0;
        for(int i = 0; i<count.length;i++){
            tong += (count[i]*count[i]);
        }
        return 1- tong;
    }
    private SplitResult split(double[][] X, int[] y, int featureIndex, double threshold){
        List<Integer> leftLabels = new ArrayList<>();
        List<double[]> leftFeatures = new ArrayList<>();
        List<Integer> rightLabels = new ArrayList<>();
        List<double[]> rightFeatures = new ArrayList<>();
        
        int n = y.length;
        
        for(int i =0; i<n ; i++){
            if(X[i][featureIndex]<=threshold){
                leftLabels.add(y[i]);
                leftFeatures.add(X[i]);

            }
            else{
                rightLabels.add(y[i]);
                rightFeatures.add(X[i]);
            }
        }
        return new SplitResult(leftLabels, leftFeatures, rightLabels, rightFeatures);
    }
    static class SplitResult{
        List<Integer> leftLabels;
        List<double[]> leftFeatures;
        List<Integer> rightLabels;
        List<double[]> rightFeatures;
        public SplitResult(List<Integer> leftLabels,List<Integer> rightLabels){
            this.leftLabels = leftLabels;
            this.rightLabels = rightLabels;
        }
        public SplitResult(List<Integer> leftLabels,List<double[]> leftFeatures,List<Integer> rightLabels,List<double[]> rightFeatures){
            this.leftLabels = leftLabels;
            this.rightLabels = rightLabels;
            this.leftFeatures = leftFeatures;
            this.rightFeatures = rightFeatures;
        }

    }
    public double compute_gini(double[][] X, int[] y, int featureIndex,double threshold){
        
        SplitResult res  = split(X, y, featureIndex, threshold);
        List<Integer> leftLabels = res.leftLabels;
        List<Integer> rightLables = res.rightLabels;
        int n1 = leftLabels.size();
        int n2= rightLables.size();
        int n=y.length;
        if (n1==0||n2==0) return Double.MAX_VALUE;
        double leftGini= giniImpurity(leftLabels);
        double rightGini = giniImpurity(rightLables);

        return ((double)n1/n)*leftGini +((double)n2/n)*rightGini;

    }
    public double entropy(List<Integer> labels){
        double[] count = prob(labels);
        double en = 0;
        for(int i = 0;i<count.length;i++){
            en-= (count[i] *Math.log(count[i]));
        }
        return en/Math.log(2);
    }
    public double compute_entropy(double[][] X, int[] y, int featureIndex,double threshold){
        SplitResult res = split(X, y, featureIndex, threshold);
        int n =y.length;
        List<Integer>leftLabels = res.leftLabels;
        List<Integer>rightLabels = res.rightLabels;
        int n1 = leftLabels.size();
        int n2 = rightLabels.size();
        if(n1==0||n2 == 0) return Double.MAX_VALUE;
        double leftEntro = entropy(leftLabels);
        double rightEntro = entropy(rightLabels);
        return ((double)n1/n)*leftEntro +((double) n2/n)*rightEntro;
    }
    public double significant(double[][] X, int[] y, int featureIndex,double threshold, String criterion){
        if( criterion.equals("gini")){
            return compute_gini(X, y, featureIndex, threshold);
        }
        else{
            return compute_entropy(X, y, featureIndex, threshold);
        }
    }
    public double gain(double[][] X, int[] y, int featureIndex,double threshold){
        double enD = entropy( Arrays.stream(y).boxed().toList());
        double enDA = compute_entropy(X, y, featureIndex, threshold);
        return enD-enDA;
    }
    public Node findBestSplit(double[][] X, int[] y){
   
        int bestFeatureIndex = 0;
        double bestThreshold = 0;
        double bestSignificant = Double.MAX_VALUE;
        for ( int i = 0;i<X[0].length;i++){
            Set<Double> uniqueThresholds = new HashSet<>();
            for (int row = 0; row < X.length; row++) {
                uniqueThresholds.add(X[row][i]);
            }
            for(double threshold:uniqueThresholds){
                double res = significant(X, y, i, threshold, "gini");
                if (res<bestSignificant){
                    bestSignificant = res;
                    bestThreshold= threshold;
                    bestFeatureIndex = i;
                }
                
            }
        }
        return new Node(bestFeatureIndex,bestThreshold,bestSignificant);
    }
    private int majorityVote(int[] y){
        Map<Integer,Integer> counts = new HashMap<>();
        for(int label:y){
            counts.put(label,counts.getOrDefault(label,0)+1);
        }
        int bestLabel = y[0];
        int maxCount = -1;
        for( Map.Entry<Integer, Integer> entry: counts.entrySet()){
            if(entry.getValue()>maxCount){
                maxCount = entry.getValue();
                bestLabel = entry.getKey();
            }
        }
        return bestLabel;
    }
    public void fit (double[][] X, int[] y){
       
        this.root =buildTree(X, y,0);
    }

    public Node buildTree(double[][]X, int[] y,int depth){
        List<Integer> currentLabels = new ArrayList<>();
        for (int label : y) currentLabels.add(label);
        
        if (giniImpurity(currentLabels) == 0 ||depth>=maxDepth) return new Node(majorityVote(y));
        Node next = findBestSplit(X, y);
        if (next.index == -1 ||next.significant == Double.MAX_VALUE){
            return new Node(majorityVote(y));
        }
        SplitResult res = split(X, y, next.index, next.threshold);
        List<Integer> leftLabels = res.leftLabels;
        List<Integer> rightLabels = res.rightLabels;
        double[][] Xleft = res.leftFeatures.toArray(new double[0][]);
        double[][] Xright = res.rightFeatures.toArray(new double[0][]);
        int[] yleft = leftLabels.stream().mapToInt(Integer::intValue).toArray();
        int[] yright = rightLabels.stream().mapToInt(Integer::intValue).toArray();
        next.left = buildTree(Xleft, yleft,depth+1);
        next.right = buildTree(Xright, yright,depth+1);
        return next;
    } 
    public int predict(double[] sample){
        Node curr = root;
        while (curr.label == Integer.MIN_VALUE){
            if(sample[curr.index]<= curr.threshold){
                curr=curr.left;
            }
            else{
                curr=curr.right;
            }
        }
        return curr.label;


    }
    public static void main(String[] args) {
        // 1. Tạo dữ liệu huấn luyện (X: [Điểm thi, Số buổi vắng], y: 0 = Trượt, 1 = Đỗ)
        double[][] X_train = {
            {4.0, 5}, // Trượt (điểm thấp, vắng nhiều)
            {4.5, 4}, // Trượt
            {5.0, 6}, // Trượt
            {6.0, 1}, // Đỗ (điểm khá, đi học đầy đủ)
            {7.5, 2}, // Đỗ
            {8.0, 0}, // Đỗ
            {9.0, 1}, // Đỗ
            {5.5, 4}  // Trượt (điểm trung bình nhưng vắng nhiều)
        };
        int[] y_train = {0, 0, 0, 1, 1, 1, 1, 0};

        // 2. Khởi tạo và huấn luyện mô hình với độ sâu tối đa = 3
        decision_tree tree = new decision_tree(3);
        tree.fit(X_train, y_train);

        // 3. Chạy thử hàm predict trên các mẫu dữ liệu mới
        double[][] X_test = {
            {8.5, 1}, // Kỳ vọng: 1 (Đỗ)
            {3.5, 5}, // Kỳ vọng: 0 (Trượt)
            {6.5, 0}, // Kỳ vọng: 1 (Đỗ)
            {4.8, 3}  // Kỳ vọng: 0 (Trượt)
        };

        System.out.println("=== KẾT QUẢ DỰ ĐOÁN ===");
        for (int i = 0; i < X_test.length; i++) {
            int pred = tree.predict(X_test[i]);
            System.out.printf("Mẫu %d [Điểm=%.1f, Vắng=%.0f] -> Dự đoán: %d (%s)%n",
                    i + 1,
                    X_test[i][0],
                    X_test[i][1],
                    pred,
                    pred == 1 ? "Đỗ" : "Trượt");
        }
    }
}
    

